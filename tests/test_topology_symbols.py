"""Regression tests for element-symbol inference across topology importers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.prep._amber_io import AmberPrmtop
from mlx_atomistic.prep._errors import TopologyImportError
from mlx_atomistic.prep.gromacs import import_gromacs_top_gro
from mlx_atomistic.prep.topology_import import (
    _ELEMENT_MASSES,
    _ELEMENT_SYMBOLS,
    _amber_all_atom_type_contexts,
    _coordinate_name_conflict,
    _infer_symbol,
    import_amber_prmtop,
    import_charmm_psf,
)


def _write_amber_prmtop(
    path: Path,
    *,
    atom_names: list[str],
    masses: list[float],
    amber_atom_types: list[str] | None = None,
    atomic_numbers: list[int] | None = None,
    atomic_number_format: str = "%FORMAT(10I8)",
    include_empty_atomic_number: bool = False,
    residue_labels: list[str] | None = None,
    residue_pointers: list[int] | None = None,
) -> None:
    atom_count = len(atom_names)
    type_indices = list(range(1, atom_count + 1))
    packed_indices = []
    pair_count = 0
    for i in range(atom_count):
        for j in range(atom_count):
            if j >= i:
                pair_count += 1
                packed_indices.append(pair_count)
            else:
                packed_indices.append(packed_indices[j * atom_count + i])
    labels = residue_labels or ["LIG"]
    pointers = residue_pointers or [1]
    sections = [
        "%VERSION  VERSION_STAMP = V0001.000",
        "%FLAG POINTERS",
        "%FORMAT(10I8)",
        f"{atom_count:8d}{atom_count:8d}",
        "%FLAG ATOM_NAME",
        "%FORMAT(20a4)",
        "".join(f"{name:<4s}" for name in atom_names),
        "%FLAG CHARGE",
        "%FORMAT(5E16.8)",
        "".join(f"{0.0:16.8E}" for _ in range(atom_count)),
        "%FLAG MASS",
        "%FORMAT(5E16.8)",
        "".join(f"{mass:16.8E}" for mass in masses),
        "%FLAG ATOM_TYPE_INDEX",
        "%FORMAT(10I8)",
        "".join(f"{idx:8d}" for idx in type_indices),
    ]
    if amber_atom_types is not None:
        sections.extend(
            [
                "%FLAG AMBER_ATOM_TYPE",
                "%FORMAT(20a4)",
                "".join(f"{atom_type:<4s}" for atom_type in amber_atom_types),
            ]
        )
    if include_empty_atomic_number:
        sections.extend(["%FLAG ATOMIC_NUMBER", atomic_number_format])
    elif atomic_numbers is not None:
        if "I" in atomic_number_format.upper():
            values_line = "".join(f"{int(value):8d}" for value in atomic_numbers)
        else:
            values_line = "".join(f"{float(value):16.8E}" for value in atomic_numbers)
        sections.extend(["%FLAG ATOMIC_NUMBER", atomic_number_format, values_line])
    sections.extend(
        [
            "%FLAG RESIDUE_LABEL",
            "%FORMAT(20a4)",
            "".join(f"{label:<4s}" for label in labels),
            "%FLAG RESIDUE_POINTER",
            "%FORMAT(10I8)",
            "".join(f"{ptr:8d}" for ptr in pointers),
            "%FLAG NONBONDED_PARM_INDEX",
            "%FORMAT(10I8)",
            "".join(f"{idx:8d}" for idx in packed_indices),
            "%FLAG LENNARD_JONES_ACOEF",
            "%FORMAT(5E16.8)",
            "".join(f"{4.0:16.8E}" for _ in range(pair_count)),
            "%FLAG LENNARD_JONES_BCOEF",
            "%FORMAT(5E16.8)",
            "".join(f"{4.0:16.8E}" for _ in range(pair_count)),
        ]
    )
    path.write_text("\n".join(sections) + "\n")


def _write_amber_coords(path: Path, atom_count: int) -> None:
    values = [coord for idx in range(atom_count) for coord in (float(idx), 0.0, 0.0)]
    path.write_text(
        "symbols test\n"
        f"{atom_count:5d}\n"
        + "".join(f"{value:12.7f}" for value in values)
        + "\n"
    )


def test_element_tables_cover_all_118_elements_in_order():
    assert len(_ELEMENT_SYMBOLS) == 119
    assert _ELEMENT_SYMBOLS[0] == ""
    assert _ELEMENT_SYMBOLS[1] == "H"
    assert _ELEMENT_SYMBOLS[118] == "Og"
    assert tuple(_ELEMENT_MASSES) == _ELEMENT_SYMBOLS[1:]


def test_infer_symbol_backward_compatibility_without_mass_or_atomic_number():
    assert _infer_symbol("CA", "CT") == "Ca"
    assert _infer_symbol("CL", "C") == "Cl"
    assert _infer_symbol("NA", "N") == "Na"
    assert _infer_symbol("EPW", "EP") == "E"
    assert _infer_symbol("2", "1") == "C"
    assert _infer_symbol("", "") == "C"


@pytest.mark.parametrize(
    ("name", "atom_type", "mass", "atomic_number", "expected"),
    [
        ("CA", "CT", 40.078, 6, "C"),
        ("X1", "X2", 3.024, 1, "H"),
        ("CA", "CA", 40.078, 20, "Ca"),
        ("CL", "CL", 35.45, 17, "Cl"),
        ("NA", "NA", 22.99, 11, "Na"),
        ("CA", "CT", 12.011, 0, "C"),
        ("CA", "CA", 40.078, -1, "Ca"),
    ],
)
def test_infer_symbol_explicit_atomic_number_precedence_and_unspecified_fallback(
    name: str,
    atom_type: str,
    mass: float,
    atomic_number: int,
    expected: str,
):
    assert _infer_symbol(name, atom_type, mass=mass, atomic_number=atomic_number) == expected


@pytest.mark.parametrize("bad_atomic_number", [119, 999, True, 6.5, float("nan")])
def test_infer_symbol_rejects_invalid_atomic_number(bad_atomic_number):
    with pytest.raises(ValueError, match="atomic_number"):
        _infer_symbol("C1", "C", mass=12.011, atomic_number=bad_atomic_number)


@pytest.mark.parametrize(
    ("name", "atom_type", "mass", "expected"),
    [
        ("CA", "CT", 12.011, "C"),
        ("CA", "CA", 12.011, "C"),
        ("CA", "CT", 8.0, "C"),
        ("CA", "CA", 40.078, "Ca"),
        ("NA", "NA", 14.007, "N"),
        ("NA", "NA", 9.9, "N"),
        ("NA", "NA", 22.99, "Na"),
        ("CL1", "CL", 12.011, "C"),
        ("CL1", "CT", 6.0, "C"),
        ("CL", "CL", 35.45, "Cl"),
        ("BR1", "B", 10.811, "B"),
        ("BR", "BR", 79.904, "Br"),
        ("MG", "MG", 24.305, "Mg"),
        ("ZN", "ZN", 65.38, "Zn"),
        ("FE", "F", 18.998, "F"),
        ("FE", "FE", 55.845, "Fe"),
        ("HA", "HA", 3.024, "H"),
        ("HB", "HB", 3.024, "H"),
        ("HD", "HD", 3.024, "H"),
        ("HG", "HG", 1.008, "H"),
        ("HG", "HG", 3.024, "H"),
        ("HG", "HG", 200.59, "Hg"),
        ("HE", "HE", 1.008, "H"),
        ("HE", "HE", 2.014, "H"),
        ("HE", "HE", 3.024, "H"),
        ("HE", "HE", 4.032, "H"),
        ("H91", "HEL1", 4.032, "H"),
        ("HE", "HE", 4.0026, "He"),
        ("CAY", "CT3", 2.939, "C"),
        ("CA", "CT1", 8.987, "C"),
        ("CA", "CT2", 5.963, "C"),
        ("C21", "CL", 12.011, "C"),
        ("CD1", "CA", 12.011, "C"),
        ("CE", "CT", 12.011, "C"),
        ("CR", "CR", 12.011, "C"),
        ("CS", "CS", 132.905, "Cs"),
        ("CU", "CU", 63.546, "Cu"),
        ("CO", "C", 12.011, "C"),
        ("CO", "CO", 58.933, "Co"),
        ("NE2", "NA", 14.007, "N"),
        ("NE", "NE", 20.18, "Ne"),
        ("NB", "NB", 14.007, "N"),
        ("ND2", "N", 14.007, "N"),
        ("NI", "NI", 58.693, "Ni"),
        ("NO", "NO", 14.007, "N"),
        ("OS", "OS", 15.999, "O"),
        ("PB", "P", 30.974, "P"),
        ("SE", "SE", 78.971, "Se"),
        ("SI", "SI", 28.085, "Si"),
        ("SI", "SI", 30.04, "S"),
        ("SOD", "SOD", 22.99, "Na"),
        ("SOD", "NA", 22.99, "Na"),
        ("SOD", "SOD", 32.06, "S"),
        ("POT", "POT", 39.098, "K"),
        ("CHL", "IM", 35.45, "Cl"),
        ("CHL1", "CT", 12.011, "C"),
        ("CAL", "C0", 40.08, "Ca"),
        ("CES", "CES", 132.905, "Cs"),
        ("BAR", "BAR", 137.327, "Ba"),
        ("LIT", "LIT", 6.94, "Li"),
        ("RUB", "RUB", 85.468, "Rb"),
        ("EPW", "EP", 0.0, "E"),
        ("MW", "MW", 0.0, "M"),
        ("2", "1", 12.011, "C"),
    ],
)
def test_infer_symbol_mass_disambiguation_and_hmr_safety(
    name: str,
    atom_type: str,
    mass: float,
    expected: str,
):
    assert _infer_symbol(name, atom_type, mass=mass) == expected


def test_real_amber_and_charmm_fixtures_classify_ca_as_carbon():
    amber = import_amber_prmtop(
        prmtop_path=Path("tests/fixtures/amber/alanine-dipeptide-implicit.prmtop"),
        coords_path=Path("tests/fixtures/amber/alanine-dipeptide-implicit.inpcrd"),
    )
    amber_counts = Counter(amber.symbols.tolist())
    assert amber_counts == Counter({"C": 6, "H": 12, "N": 2, "O": 2})
    assert str(amber.atom_names[8]).strip() == "CA"
    assert str(amber.symbols[8]) == "C"
    assert amber.metadata.selections["hydrogen_count"] == 12

    fixture_root = Path("tests/fixtures/charmm")
    charmm = import_charmm_psf(
        psf_path=fixture_root / "native-mini.psf",
        params=[fixture_root / "native-mini.prm"],
        coords_path=fixture_root / "native-mini.pdb",
    )
    assert charmm.symbols.tolist() == ["N", "H", "C", "H", "C", "O", "C", "H"]
    assert charmm.metadata.selections["hydrogen_count"] == 3


def test_import_amber_with_atomic_number_including_hmr_ions_and_unspecified(tmp_path: Path):
    prmtop = tmp_path / "with_z.prmtop"
    coords = tmp_path / "with_z.inpcrd"
    names = ["CA", "NA", "CL", "CA", "NA", "CL", "MG", "ZN", "FE", "BR", "HE", "CA", "CA", "CA"]
    types = ["CA", "NA", "CL", "CA", "NA", "CL", "MG", "ZN", "FE", "BR", "HE", "CT", "CT", "CA"]
    masses = [
        12.011, 14.007, 12.011, 40.078, 22.99, 35.45, 24.305,
        65.38, 55.845, 79.904, 3.024, 8.0, 12.011, 40.078,
    ]
    atomic_numbers = [6, 7, 6, 20, 11, 17, 12, 30, 26, 35, 1, 6, 0, -1]
    _write_amber_prmtop(
        prmtop,
        atom_names=names,
        amber_atom_types=types,
        masses=masses,
        atomic_numbers=atomic_numbers,
    )
    _write_amber_coords(coords, len(names))

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    assert prepared.symbols.tolist() == [
        "C", "N", "C", "Ca", "Na", "Cl", "Mg", "Zn", "Fe", "Br", "H", "C", "C", "Ca",
    ]
    assert prepared.metadata.selections["hydrogen_count"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"atomic_numbers": [6]},
        {"include_empty_atomic_number": True},
        {"atomic_numbers": [6, 999]},
        {"atomic_numbers": [6, 1], "atomic_number_format": "%FORMAT(5E16.8)"},
    ],
    ids=["short_length", "empty_flag", "out_of_range", "non_integer_format"],
)
def test_import_amber_fails_closed_on_malformed_atomic_number(tmp_path: Path, kwargs: dict):
    prmtop = tmp_path / "bad_z.prmtop"
    coords = tmp_path / "bad_z.inpcrd"
    _write_amber_prmtop(
        prmtop,
        atom_names=["CA", "HE"],
        amber_atom_types=["CA", "HE"],
        masses=[12.011, 1.008],
        **kwargs,
    )
    _write_amber_coords(coords, 2)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_atom_arrays",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_without_atomic_number_uses_mass_disambiguation(tmp_path: Path):
    prmtop = tmp_path / "no_z.prmtop"
    coords = tmp_path / "no_z.inpcrd"
    names = ["CA", "NA", "CL", "MG", "ZN", "FE", "BR", "HG", "HE", "CA", "CA", "NA", "CL", "HE"]
    types = ["CA", "NA", "CL", "MG", "ZN", "FE", "BR", "HG", "HE", "CT", "CA", "NA", "CL", "HE"]
    masses = [
        12.011, 14.007, 12.011, 24.305, 65.38, 55.845, 79.904,
        200.59, 3.024, 8.0, 40.078, 22.99, 35.45, 4.0026,
    ]
    _write_amber_prmtop(
        prmtop,
        atom_names=names,
        amber_atom_types=types,
        masses=masses,
    )
    _write_amber_coords(coords, len(names))

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    assert prepared.symbols.tolist() == [
        "C", "N", "C", "Mg", "Zn", "Fe", "Br", "Hg", "H", "C", "Ca", "Na", "Cl", "He",
    ]
    assert prepared.metadata.selections["hydrogen_count"] == 1


def test_amber_all_atom_type_contexts_uses_atomic_number_and_mass():
    topology = AmberPrmtop(
        flags={
            "POINTERS": [5, 5],
            "ATOM_TYPE_INDEX": [1, 2, 3, 4, 5],
            "ATOM_NAME": ["X1", "X2", "CA", "CA", "HE"],
            "AMBER_ATOM_TYPE": ["X1", "X2", "CT", "CA", "HE"],
            "MASS": [15.999, 1.008, 12.011, 40.078, 3.024],
            "ATOMIC_NUMBER": [8, 1, 0, 0, 0],
            "RESIDUE_LABEL": ["WAT", "LIG"],
            "RESIDUE_POINTER": [1, 3],
        },
        formats={},
    )
    contexts = _amber_all_atom_type_contexts(topology)
    assert [contexts[idx]["symbol"] for idx in (1, 2, 3, 4, 5)] == ["O", "H", "C", "CA", "H"]

    malformed = AmberPrmtop(
        flags={
            "POINTERS": [2, 2],
            "ATOM_TYPE_INDEX": [1, 2],
            "ATOM_NAME": ["OW", "HW"],
            "MASS": [15.999, 1.008],
            "ATOMIC_NUMBER": [8, 999],
        },
        formats={},
    )
    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_atom_arrays",
    ):
        _amber_all_atom_type_contexts(malformed)


def test_native_charmm_psf_uses_mass_and_resolved_type(tmp_path: Path):
    psf = tmp_path / "symbols.psf"
    prm = tmp_path / "symbols.prm"
    pdb = tmp_path / "symbols.pdb"
    psf.write_text(
        "PSF EXT\n\n"
        "       8 !NATOM\n"
        "       1 A        1        ALA      CA       CT1      0.000000       12.0110           0\n"
        "       2 A        2        CLA      CLA      CLA     -1.000000       35.4500           0\n"
        "       3 A        3        CAL      CAL      CAL      2.000000       40.0780           0\n"
        "       4 A        4        SOD      SOD      SOD      1.000000       22.9900           0\n"
        "       5 A        5        SOD      SOD      NA       1.000000       22.9900           0\n"
        "       6 A        6        LIG      NA       NA       0.000000       14.0070           0\n"
        "       7 A        7        LIG      CL       1        0.000000       12.0110           0\n"
        "       8 A        8        LIG      HE       HE       0.000000        3.0240           0\n"
        "       0 !NBOND: bonds\n"
        "       0 !NTHETA: angles\n"
        "       0 !NPHI: dihedrals\n"
        "       0 !NIMPHI: impropers\n"
        "       0 !NNB\n"
        "       0 !NDON\n"
        "       0 !NACC\n"
    )
    prm.write_text(
        "MASS 1 CT1 12.0110\n\n"
        "NONBONDED nbxmod 5 atom cdiel shift vatom vdistance vswitch -\n"
        "cutnb 12.0 ctofnb 10.0 ctonnb 8.0 eps 1.0 e14fac 1.0 wmin 1.5\n"
        "CT1 0.0 -0.10 1.9\n"
        "CLA 0.0 -0.10 2.2\n"
        "CAL 0.0 -0.10 1.4\n"
        "SOD 0.0 -0.10 1.3\n"
        "NA  0.0 -0.10 1.8\n"
        "HE  0.0 -0.02 1.2\n"
        "END\n"
    )
    names = ["CA", "CLA", "CAL", "SOD", "SOD", "NA", "CL", "HE"]
    pdb_lines = [
        f"ATOM  {idx + 1:5d}  {name:<3s} LIG A   1    {float(idx):8.3f}   0.000   0.000  1.00  0.00"
        for idx, name in enumerate(names)
    ]
    pdb.write_text("\n".join([*pdb_lines, "END"]) + "\n")

    prepared = import_charmm_psf(psf_path=psf, params=[prm], coords_path=pdb)
    assert prepared.symbols.tolist() == ["C", "Cl", "Ca", "Na", "Na", "N", "C", "H"]
    assert prepared.atom_types[6] == "CT1"
    assert prepared.metadata.selections["hydrogen_count"] == 1


def test_gromacs_import_uses_mass_for_symbol_disambiguation(tmp_path: Path):
    top = tmp_path / "symbols.top"
    gro = tmp_path / "symbols.gro"
    top.write_text(
        "[ defaults ]\n"
        "1 2 no 0.5 0.8333333333\n\n"
        "[ atomtypes ]\n"
        "CA   12.011 0.0 A 0.34 0.20\n"
        "CAL  40.078 0.0 A 0.24 0.40\n"
        "NA   14.007 0.0 A 0.32 0.20\n"
        "SOD  22.990 0.0 A 0.25 0.20\n"
        "CL   12.011 0.0 A 0.34 0.20\n"
        "CLA  35.450 0.0 A 0.44 0.40\n"
        "HE    3.024 0.0 A 0.25 0.10\n"
        "HEL   4.003 0.0 A 0.26 0.10\n\n"
        "[ moleculetype ]\n"
        "SYM 3\n\n"
        "[ atoms ]\n"
        "1 CA  1 LIG CA  1 0.0 12.011\n"
        "2 CAL 2 CA  CA  1 0.0 40.078\n"
        "3 NA  1 LIG NA  1 0.0 14.007\n"
        "4 SOD 3 NA  NA  1 0.0 22.990\n"
        "5 CL  1 LIG CL  1 0.0 12.011\n"
        "6 CLA 4 CL  CL  1 0.0 35.450\n"
        "7 HE  1 LIG HE  1 0.0  3.024\n"
        "8 HEL 5 HE  HE  1 0.0  4.003\n"
        "9 CA  1 LIG CA2 1 0.0 40.078\n\n"
        "[ system ]\n"
        "Symbol disambiguation test\n\n"
        "[ molecules ]\n"
        "SYM 1\n"
    )
    gro_rows = [
        f"    1LIG    A{idx + 1:<2d}{idx + 1:5d}   {idx * 0.1:5.3f}   0.000   0.000"
        for idx in range(9)
    ]
    gro.write_text(
        "\n".join(["Symbol disambiguation test", "9", *gro_rows, "   3.00000   3.00000   3.00000"])
        + "\n"
    )

    prepared = import_gromacs_top_gro(top_path=top, gro_path=gro)
    assert prepared.symbols.tolist() == ["C", "Ca", "N", "Na", "C", "Cl", "H", "He", "Ca"]
    assert prepared.metadata.selections["hydrogen_count"] == 1


def test_gromacs_import_uses_atomtype_atomic_number_columns(tmp_path: Path):
    top = tmp_path / "atnum.top"
    gro = tmp_path / "atnum.gro"
    top.write_text(
        "[ defaults ]\n"
        "1 2 no 0.5 0.8333333333\n\n"
        "[ atomtypes ]\n"
        "; 8-col (bond_type + at.num), 7-col (at.num), 7-col (bond_type), and 7-col (at.num=0)\n"
        "CA   CT   6 12.011 0.0 A 0.34 0.20\n"
        "HX        1  4.032 0.0 A 0.25 0.10\n"
        "CL   CT     12.011 0.0 A 0.34 0.20\n"
        "NA        0 22.990 0.0 A 0.25 0.20\n\n"
        "[ moleculetype ]\n"
        "ATN 3\n\n"
        "[ atoms ]\n"
        "1 CA 1 LIG CA 1 0.0 40.078\n"
        "2 HX 1 LIG HE 1 0.0  4.032\n"
        "3 CL 1 LIG CL 1 0.0 12.011\n"
        "4 NA 2 NA  NA 1 0.0 22.990\n\n"
        "[ system ]\n"
        "Atomtype atomic number test\n\n"
        "[ molecules ]\n"
        "ATN 1\n"
    )
    gro.write_text(
        "Atomtype atomic number test\n"
        "4\n"
        "    1LIG     CA    1   0.000   0.000   0.000\n"
        "    1LIG     HE    2   0.100   0.000   0.000\n"
        "    1LIG     CL    3   0.200   0.000   0.000\n"
        "    2NA      NA    4   0.300   0.000   0.000\n"
        "   3.00000   3.00000   3.00000\n"
    )

    prepared = import_gromacs_top_gro(top_path=top, gro_path=gro)
    assert prepared.symbols.tolist() == ["C", "H", "C", "Na"]
    assert prepared.metadata.selections["hydrogen_count"] == 1

    bad_top = tmp_path / "bad_atnum.top"
    bad_top.write_text(top.read_text().replace("CA   CT   6", "CA   CT 999"))
    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:gromacs_malformed_atomtypes",
    ):
        import_gromacs_top_gro(top_path=bad_top, gro_path=gro)


def _name_conflict(topology: str, given: str, *, width: int = 4, bonds=(), charges=None):
    """Compare names written as ``NAME`` or ``NAME:Element`` within one residue."""

    names, _, elements = zip(*(atom.partition(":") for atom in topology.split()), strict=True)
    symbols = [element or name[0].upper() for name, element in zip(names, elements, strict=True)]
    return _coordinate_name_conflict(
        np.asarray(given.replace("_", " ").split(","), dtype=f"<U{width}"),
        atom_names=names,
        atom_types=symbols,
        symbols=np.asarray(symbols),
        masses=np.asarray([_ELEMENT_MASSES[symbol] for symbol in symbols]),
        charges=np.zeros(len(names)) if charges is None else np.asarray(charges),
        residue_names=["RES"] * len(names),
        residue_ids=[1] * len(names),
        chain_ids=["A"] * len(names),
        bonds=np.asarray(bonds, dtype=int).reshape(-1, 2),
    )


@pytest.mark.parametrize(
    ("topology", "given", "renamed"),
    [
        ("N HN CA HB1 HB2", "N,H,CA,HB2,HB3", 3),
        ("HA1 HA2 HH31 HH32", "1HA,2HA,1HH3,2HH3", 4),
        ("OH2 H1 H2", "OW,HW1,HW2", 3),
        ("SOD:Na CLA:Cl POT:K CES:Cs ZN:Zn", "Na+,Cl-,K,CS,ZN2", 5),
        ("CD OT1 OT2", "CD1,O,OXT", 3),
        ("C1 H1", "_,_", 0),
        ("HO3A1 HO3A2", "HO3A,HO3A", 0),
        ("ca cb", "CA,CB", 0),
    ],
)
def test_coordinate_names_accept_other_conventions(topology: str, given: str, renamed: int):
    assert _name_conflict(topology, given) == (renamed, None)


@pytest.mark.parametrize(
    ("topology", "given", "atom"),
    [
        ("OW HW1 HW2", "HW1,OW,HW2", 1),
        ("SOD:Na CLA:Cl", "CLA,SOD", 1),
        ("ZN:Zn MG:Mg", "MG,ZN", 1),
        ("CB CAL:Ca", "CAL,C1", 2),
        ("OH2 POT:K", "POT,OH2", 1),
    ],
)
def test_coordinate_names_refuse_another_element(topology: str, given: str, atom: int):
    _, conflict = _name_conflict(topology, given)
    assert conflict is not None
    assert conflict.startswith(f"atom {atom} is ")


def test_coordinate_names_accept_only_interchangeable_atoms_in_another_order():
    water = {"topology": "O H1 H2", "given": "O,H2,H1", "bonds": [(0, 1), (0, 2)]}
    assert _name_conflict(**water) == (2, None)
    _, unequal_charges = _name_conflict(**water, charges=[-0.8, 0.3, 0.5])
    assert unequal_charges is not None

    # A ring edge pair may trade places only together with its hydrogens.
    ring = "CG CD1 CD2 HD1 HD2"
    bonds = [(0, 1), (2, 0), (1, 3), (2, 4)]
    assert _name_conflict(ring, "CG,CD2,CD1,HD2,HD1", bonds=bonds) == (4, None)
    _, crossed = _name_conflict(ring, "CG,CD2,CD1,HD1,HD2", bonds=bonds)
    assert crossed is not None
    assert "CD2 in the coordinate file and CD1 in topology residue RES 1" in crossed

    # Two branches of a chain are not interchangeable.
    _, chain = _name_conflict("CA CB CG CD", "CA,CG,CB,CD", bonds=[(0, 1), (1, 2), (2, 3)])
    assert chain is not None
