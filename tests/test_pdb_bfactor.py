"""Tests for PDB occupancy and B-factor parsing in prep.prepare."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.prep import prepare as prep_prepare
from mlx_atomistic.prep.prepare import PDBAtom, parse_pdb

CHARMM_MINI_PDB = Path(__file__).resolve().parent / "fixtures" / "charmm" / "native-mini.pdb"


def _pdb_line(
    *,
    record: str = "ATOM",
    serial: int = 1,
    name: str = "CA",
    resname: str = "ALA",
    chain: str = "A",
    resid: int = 1,
    xyz: tuple[float, float, float] = (1.234, 2.345, 3.456),
    occupancy: str | None = "  1.00",
    b_factor: str | None = " 23.45",
    element: str | None = "C",
) -> str:
    base = (
        f"{record:<6s}{serial:5d} {name:<4s} {resname:>3s} {chain:1s}{resid:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
    )
    assert len(base) == 54
    if occupancy is None:
        return base
    assert len(occupancy) == 6
    line = base + occupancy
    if b_factor is None:
        return line
    assert len(b_factor) == 6
    line = line + b_factor
    if element is None:
        return line
    return line + (" " * 10) + f"{element:>2s}"


def test_parse_pdb_extracts_occupancy_and_b_factor(tmp_path):
    pdb_path = tmp_path / "bfactors.pdb"
    pdb_path.write_text(
        "\n".join(
            [
                _pdb_line(serial=1, name="N", occupancy="  1.00", b_factor=" 23.45", element="N"),
                _pdb_line(serial=2, name="CA", occupancy="  0.50", b_factor="  0.00", element="C"),
                _pdb_line(
                    record="HETATM",
                    serial=3,
                    name="O",
                    resname="HOH",
                    chain="W",
                    resid=101,
                    occupancy="  1.00",
                    b_factor="112.80",
                    element="O",
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    atoms, _ = parse_pdb(pdb_path)
    assert len(atoms) == 3

    assert atoms[0].occupancy == pytest.approx(1.00)
    assert atoms[0].b_factor == pytest.approx(23.45)

    assert atoms[1].occupancy == pytest.approx(0.50)
    assert atoms[1].b_factor == pytest.approx(0.00)

    assert atoms[2].record == "HETATM"
    assert atoms[2].occupancy == pytest.approx(1.00)
    assert atoms[2].b_factor == pytest.approx(112.80)


def test_parse_pdb_returns_none_for_blank_short_or_non_numeric_columns(tmp_path):
    pdb_path = tmp_path / "edge_bfactors.pdb"
    pdb_path.write_text(
        "\n".join(
            [
                # Blank columns 55..66 with element column still present.
                _pdb_line(serial=1, occupancy="      ", b_factor="      ", element="C"),
                # Short 54-column line ending immediately after Z.
                _pdb_line(serial=2, occupancy=None, b_factor=None, element=None),
                # 60-column line with occupancy present and B-factor omitted.
                _pdb_line(serial=3, occupancy="  0.75", b_factor=None, element=None),
                # Non-numeric text in occupancy and B-factor columns.
                _pdb_line(serial=4, occupancy="  N/A ", b_factor=" **** ", element="C"),
                # Non-finite float tokens in occupancy and B-factor columns.
                _pdb_line(serial=5, occupancy="   nan", b_factor="   inf", element="C"),
                _pdb_line(serial=6, occupancy="  -inf", b_factor=" 12.50", element="C"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    atoms, _ = parse_pdb(pdb_path)
    assert len(atoms) == 6

    assert atoms[0].occupancy is None
    assert atoms[0].b_factor is None

    assert atoms[1].occupancy is None
    assert atoms[1].b_factor is None

    assert atoms[2].occupancy == pytest.approx(0.75)
    assert atoms[2].b_factor is None

    assert atoms[3].occupancy is None
    assert atoms[3].b_factor is None

    assert atoms[4].occupancy is None
    assert atoms[4].b_factor is None

    assert atoms[5].occupancy is None
    assert atoms[5].b_factor == pytest.approx(12.50)


def test_pdb_atom_defaults_occupancy_and_b_factor_to_none():
    assert "PDBAtom" in prep_prepare.__all__
    assert PDBAtom.__doc__ is not None
    assert "occupancy" in PDBAtom.__doc__
    assert "b_factor" in PDBAtom.__doc__
    atom = PDBAtom(
        serial=1,
        name="CA",
        resname="ALA",
        chain_id="A",
        resid=1,
        insertion_code="",
        element="C",
        position=np.zeros(3, dtype=np.float32),
        record="ATOM",
    )
    assert atom.occupancy is None
    assert atom.b_factor is None


def test_parse_pdb_bundled_fixture_populates_numeric_columns():
    atoms, _ = parse_pdb(CHARMM_MINI_PDB)
    assert len(atoms) > 0
    for atom in atoms:
        assert atom.occupancy is None or np.isfinite(atom.occupancy)
        assert atom.b_factor is None or np.isfinite(atom.b_factor)
