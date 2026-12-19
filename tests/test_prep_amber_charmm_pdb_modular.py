"""Targeted regression tests for modular AMBER, CHARMM, and PDB parsers."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.prep._amber_io import (
    _format_kind,
    _format_width,
    _read_amber_prmtop,
    _read_amber_restart,
)
from mlx_atomistic.prep._charmm_io import (
    _read_charmm_crd_coordinates,
    _read_charmm_parameters,
    _read_charmm_pdb_coordinates,
    _read_charmm_psf,
)
from mlx_atomistic.prep._errors import TopologyImportError
from mlx_atomistic.prep._parsing import parse_amber_restart_header_atom_count
from mlx_atomistic.prep.io import synthetic_prepared_system, write_view_pdb
from mlx_atomistic.prep.notebook import trajectory_to_multimodel_pdb
from mlx_atomistic.prep.prepare import parse_pdb
from mlx_atomistic.prep.topology_import import import_charmm_psf


def test_amber_prmtop_skips_comments_and_preserves_intermediate_blank_20a4_slots(tmp_path: Path):
    prmtop = tmp_path / "commented.prmtop"
    padded_names = "N       H2  " + (" " * 68)
    prmtop.write_text(
        "\n".join(
            [
                "%VERSION  VERSION_STAMP = V0001.000",
                "%FLAG ATOM_NAME",
                "%COMMENT 4-character atom names with an empty middle slot and 80-col padding",
                "%FORMAT(20a4)",
                padded_names,
                "%FLAG MASS",
                "%COMMENT scientific ES format descriptor",
                "%FORMAT(5ES16.8)",
                "  1.40070000E+01  1.00800000E+00  1.00800000E+00",
            ]
        )
        + "\n"
    )
    assert _format_kind("%FORMAT(5ES16.8)") == "es"
    assert _format_width("%FORMAT(5ES16.8)", default=0) == 16
    parsed = _read_amber_prmtop(prmtop)
    assert parsed.values("ATOM_NAME") == ["N", "", "H2"]
    assert np.allclose(parsed.values("MASS"), [14.007, 1.008, 1.008])


def test_amber_prmtop_reports_structured_path_line_and_flag_on_bad_number(tmp_path: Path):
    prmtop = tmp_path / "bad.prmtop"
    prmtop.write_text(
        "\n".join(
            [
                "%FLAG POINTERS",
                "%FORMAT(10I8)",
                "       3    bad_int",
            ]
        )
        + "\n"
    )
    with pytest.raises(
        TopologyImportError, match="unsupported_terms:amber_malformed_topology"
    ) as info:
        _read_amber_prmtop(prmtop)
    err = info.value
    assert err.path == prmtop
    assert err.line_number == 3
    assert err.section == "%FLAG POINTERS"
    assert "line 3" in str(err)
    assert err.blocker_string == "unsupported_terms:amber_malformed_topology"


def test_amber_prmtop_reports_bad_field_before_later_malformed_directive(tmp_path: Path):
    prmtop = tmp_path / "first-error.prmtop"
    prmtop.write_text("%FLAG MASS\n%FORMAT(5E16.8)\n 1.0D+01\n bad_mass\n%FLAG\n")
    with pytest.raises(TopologyImportError) as info:
        _read_amber_prmtop(prmtop)
    assert info.value.line_number == 4
    assert info.value.section == "%FLAG MASS"


@pytest.mark.parametrize(
    "records, bad_line",
    [
        (" 1.5\n%FORMAT(10I8)\n 2", 2),
        ("%FORMAT(5E16.8)\n 1.5\n%FORMAT(10I8)\n 2", 4),
        ("%FORMAT(10I8)\n 1\n%FLAG POINTERS\n 1.5", 4),
    ],
)
def test_amber_prmtop_rejects_ambiguous_section_types(tmp_path: Path, records, bad_line):
    prmtop = tmp_path / "ambiguous.prmtop"
    prmtop.write_text(f"%FLAG POINTERS\n{records}\n")
    with pytest.raises(TopologyImportError) as info:
        _read_amber_prmtop(prmtop)
    assert info.value.line_number == bad_line
    assert info.value.section == "%FLAG POINTERS"
    assert info.value.path == prmtop
    assert "amber_malformed_prmtop" in info.value.codes


def test_amber_prmtop_closes_input_with_a_retained_error(monkeypatch):
    stream = StringIO("%FLAG POINTERS\n%FORMAT(10I8)\n bad\n")
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: stream)
    with pytest.raises(TopologyImportError) as info:
        _read_amber_prmtop(Path("bad.prmtop"))
    assert info.value.line_number == 3
    assert stream.closed


def test_amber_prmtop_switches_formats_without_losing_record_boundaries(tmp_path: Path):
    prmtop = tmp_path / "mixed.prmtop"
    prmtop.write_bytes(
        b"%FLAG IDS\r\n%FORMAT(10I8)\r\n1234567887654321\r\n"
        b"%COMMENT next line is free format\r\n 1 2\r\n"
        b"%FLAG MASS\r\n%FORMAT(5E16.8)\r\n 1.0D+01 2.5d-01\r\n"
        b"%FLAG ATOM_NAME\r\n%FORMAT(20a4)\r\nN       H2  "
    )
    parsed = _read_amber_prmtop(prmtop)
    assert parsed.flags == {
        "IDS": [12345678, 87654321, 1, 2],
        "MASS": [10.0, 0.25],
        "ATOM_NAME": ["N", "", "H2"],
    }
    assert parsed.flag_lines == {"IDS": 1, "MASS": 6, "ATOM_NAME": 9}
    assert parsed.formats["MASS"] == "%FORMAT(5E16.8)"


@pytest.mark.parametrize("charge, mass", [("nan", "12"), ("1e40", "12"), ("0", "-inf")])
def test_charmm_psf_rejects_invalid_scalar_atom_parameters(tmp_path: Path, charge, mass):
    psf = tmp_path / "invalid.psf"
    psf.write_text(f"PSF\n\n 1 !NATOM\n 1 SEG 1 RES C CT {charge} {mass} 0\n")
    with pytest.raises(TopologyImportError, match="charmm_malformed_psf_atom_parameters"):
        _read_charmm_psf(psf)


def test_amber_restart_glued_header_netcdf4_rejection_and_two_atom_velocities(tmp_path: Path):
    assert parse_amber_restart_header_atom_count("100000-0.1000000E+01") == 100000

    nc4 = tmp_path / "restart.nc4"
    nc4.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 32)
    with pytest.raises(
        TopologyImportError, match="unsupported_terms:amber_malformed_topology"
    ) as info:
        _read_amber_restart(nc4, expect_periodic_box=False)
    assert info.value.code == "amber_netcdf4_unsupported"
    assert info.value.path == nc4

    # 2-atom periodic restart with velocities (2 lines of 3 values) and NO box:
    # must not misclassify 6 velocity numbers as a 6-value periodic box line.
    rst = tmp_path / "two_atom_vel.rst7"
    rst.write_text(
        "\n".join(
            [
                "two-atom restart",
                "    2  0.0000000E+00",
                "   1.0000000   2.0000000   3.0000000   4.0000000   5.0000000   6.0000000",
                "   0.1000000   0.2000000   0.3000000",
                "   0.4000000   0.5000000   0.6000000",
            ]
        )
        + "\n"
    )
    pos, vel, lengths, matrix = _read_amber_restart(rst, expect_periodic_box=True)
    assert pos.shape == (2, 3)
    assert vel.shape == (2, 3)
    assert lengths.size == 0
    assert matrix.size == 0

    bad_rst = tmp_path / "bad_line.inpcrd"
    bad_rst.write_text("title\n 1\n  1.0  2.0  corrupt_tok\n")
    with pytest.raises(
        TopologyImportError, match="unsupported_terms:amber_malformed_topology"
    ) as bad_info:
        _read_amber_restart(bad_rst, expect_periodic_box=False)
    assert bad_info.value.line_number == 3
    assert bad_info.value.path == bad_rst


def test_amber_single_atom_box_is_not_a_velocity_record(tmp_path: Path):
    restart = tmp_path / "single.rst7"
    restart.write_text("ion\n 1\n 1.0 2.0 3.0\n 20.0 21.0 22.0 90.0 90.0 90.0\n")
    _, velocities, lengths, matrix = _read_amber_restart(restart, expect_periodic_box=True)
    assert velocities.size == 0
    np.testing.assert_allclose(lengths, [20, 21, 22])
    np.testing.assert_allclose(matrix, np.diag(lengths), atol=1e-6)

    restart.write_text("ion\n 1\n 1.0 2.0 3.0\n 0.1 0.2 0.3\n 20.0 21.0 22.0\n")
    _, velocities, lengths, _ = _read_amber_restart(restart, expect_periodic_box=True)
    np.testing.assert_allclose(velocities, [[2.045482706, 4.090965412, 6.136448118]])
    np.testing.assert_allclose(lengths, [20, 21, 22])


@pytest.mark.parametrize("angles", ["-90 90 90", "90 270 90", "90 90 450", "60 60 120"])
def test_invalid_cell_angles_rejected_by_amber_and_charmm(tmp_path: Path, angles: str):
    restart = tmp_path / "invalid.rst7"
    restart.write_text(f"box\n 2\n 0 0 0 1 1 1\n 20 21 22 {angles}\n")
    with pytest.raises(TopologyImportError, match="amber_invalid_periodic_box"):
        _read_amber_restart(restart, expect_periodic_box=True)
    with pytest.raises(TopologyImportError, match="charmm_invalid_periodic_box"):
        _read_charmm_pdb_coordinates([f"CRYST1 20 21 22 {angles}"])


def test_charmm_crd_handles_high_resno_glued_coords_overflow_stars_and_ext():
    # Standard 3F10.5 with glued atomno+resno (`3500010000`), `*****` overflow, and <= -100 coords.
    std_lines = [
        "* title comment",
        "*",
        "    2",
        "3500010000 TIP3 OH2  -10.12345-102.34567  15.67890 1    1      0.00000",
        "*****10001 TIP3 H1  1000.12345   2.50000  -3.25000 1    1      0.00000",
    ]
    pos, _, _ = _read_charmm_crd_coordinates(std_lines)
    assert pos.shape == (2, 3)
    assert np.allclose(pos[0], [-10.12345, -102.34567, 15.6789], atol=1e-4)
    assert np.allclose(pos[1], [1000.12345, 2.5, -3.25], atol=1e-4)

    # Extended `EXT` format: (2I10, 2X, A8, 2X, A8, 3F20.10)
    ext_line = (
        f"{100005:10d}{20005:10d}  {'TIP3':<8s}  {'OH2':<8s}"
        f"{-125.1234567890:20.10f}{250.5:20.10f}{-0.25:20.10f}"
    )
    ext_pos, _, _ = _read_charmm_crd_coordinates(["* ext", "1 EXT", ext_line])
    assert np.allclose(ext_pos[0], [-125.1234568, 250.5, -0.25], atol=1e-4)


def test_charmm_pdb_filters_altloc_stops_at_endmdl_and_ignores_zero_cryst1():
    lines = [
        "CRYST1    0.000    0.000    0.000  90.00  90.00  90.00 P 1           1",
        "ATOM      1  N  AALA A   1       1.000   2.000   3.000  0.50  0.00           N",
        "ATOM      2  N  BALA A   1       9.000   9.000   9.000  0.50  0.00           N",
        "ENDMDL",
        "ATOM      1  N   ALA A   1       5.000   5.000   5.000  1.00  0.00           N",
        "ENDMDL",
    ]
    pos, lengths, matrix = _read_charmm_pdb_coordinates(lines)
    assert pos.shape == (1, 3)
    assert np.allclose(pos[0], [1.0, 2.0, 3.0])
    assert lengths.size == 0
    assert matrix.size == 0


def test_charmm_psf_and_prm_handle_blank_segid_inline_comments_mass_codes_and_continuations(
    tmp_path: Path,
):
    psf = tmp_path / "non_xplor_blank_segid.psf"
    # Integer atom types 1 (OT) and 2 (HT), blank segid, inline `!` comment on atom line,
    # non-empty `!NDON`, and single-string `params` passed to `import_charmm_psf`.
    psf.write_text(
        "\n".join(
            [
                "PSF",
                "",
                "       1 !NTITLE",
                " REMARKS water with ! inline bang in title",
                "",
                "       3 !NATOM",
                "       1      1    TIP3 OH2     1  -0.834000       15.9994           0 ! oxygen",
                "       2      1    TIP3 H1      2   0.417000        1.0080           0",
                "       3      1    TIP3 H2      2   0.417000        1.0080           0",
                "",
                "       2 !NBOND: bonds",
                "       1       2       1       3",
                "",
                "       1 !NTHETA: angles",
                "       2       1       3",
                "",
                "       1 !NDON: donors",
                "       1       2",
            ]
        )
        + "\n"
    )
    prm = tmp_path / "water.prm"
    prm.write_text(
        "\n".join(
            [
                "* CHARMM36 style with ATOMS/MASS, continuations, and dihedral overrides",
                "*",
                "ATOMS",
                "MASS     1 OT     15.99940 ! water oxygen",
                "MASS     2 HT      1.00800 ! water hydrogen",
                "",
                "BONDS",
                "HT   OT    450.000     0.9572",
                "",
                "ANGLES",
                "HT   OT   HT     55.000   104.5200",
                "",
                "DIHEDRALS",
                "OT   HT   HT   OT     0.1000  1     0.00",
                "OT   HT   HT   OT     0.2500  1   180.00 ! override n=1",
                "OT   HT   HT   OT     0.1500  3     0.00 ! reversed second multiplicity",
                "",
                "NONBONDED nbxmod  5 atom cdiel fshift vatom vdistance vfswitch -",
                "cutnb 14.0 ctofnb 12.0 ctonnb 10.0 eps 1.0 e14fac 1.0 wmin 1.5",
                "OT     0.000000  -0.152100     1.768200",
                "HT     0.000000  -0.046000     0.224500",
                "END",
            ]
        )
        + "\n"
    )
    crd = tmp_path / "water.crd"
    crd.write_text(
        "\n".join(
            [
                "* water coords",
                "3",
                "    1    1 TIP3 OH2    0.00000   0.00000   0.00000      1      0.00000",
                "    2    1 TIP3 H1     0.95720   0.00000   0.00000      1      0.00000",
                "    3    1 TIP3 H2    -0.23999   0.92663   0.00000      1      0.00000",
            ]
        )
        + "\n"
    )

    parsed_psf = _read_charmm_psf(psf)
    assert len(parsed_psf.atoms) == 3
    assert parsed_psf.atoms[0].segid == ""
    assert parsed_psf.atoms[0].mass == pytest.approx(15.9994)

    parsed_prm = _read_charmm_parameters(str(prm))
    assert "CTONNB" not in parsed_prm.nonbonded
    assert parsed_prm.mass_types == {1: "OT", 2: "HT"}
    dihe_terms = next(iter(parsed_prm.dihedrals.values()))
    assert len(dihe_terms) == 2

    # Pass `params=str(prm)` as a single string (previously iterated over characters!).
    prepared = import_charmm_psf(psf_path=psf, params=str(prm), coords_path=crd)
    assert prepared.atom_count == 3
    assert list(prepared.atom_types) == ["OT", "HT", "HT"]


def test_pdb_hybrid36_overflow_preserves_columns_and_glued_conect(tmp_path: Path):
    base = synthetic_prepared_system()
    high_res = np.asarray([10000, 40000], dtype=np.int32)
    base_with_high_res = type(base)(
        **{
            **{field: getattr(base, field) for field in base.__dataclass_fields__},
            "residue_ids": high_res,
            "positions": np.asarray([[-105.125, 12.5, 3.25], [1.0, 2.0, 3.0]], dtype=np.float32),
        }
    )
    pdb_path = tmp_path / "view.pdb"
    write_view_pdb(pdb_path, base_with_high_res)
    atom_lines = [
        ln for ln in pdb_path.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))
    ]
    assert len(atom_lines) == 2
    for ln in atom_lines:
        # Fixed PDB x, y, z columns 30..54 must remain exact 8.3f floats!
        float(ln[30:38])
        float(ln[38:46])
        float(ln[46:54])

    multi_pdb = tmp_path / "traj.pdb"
    traj = np.stack([base_with_high_res.positions, base_with_high_res.positions + 1.0], axis=0)
    record = SimpleNamespace(sampled_positions=traj)
    multi_pdb.write_text(trajectory_to_multimodel_pdb(base_with_high_res, record))
    parsed_atoms, _ = parse_pdb(multi_pdb)
    # `parse_pdb` stops at ENDMDL after Model 1 and decodes hybrid-36 residue IDs!
    assert len(parsed_atoms) == 2
    assert [atom.resid for atom in parsed_atoms] == [10000, 40000]
    assert np.allclose(parsed_atoms[0].position, [-105.125, 12.5, 3.25], atol=1e-3)

    conect_pdb = tmp_path / "glued_conect.pdb"
    conect_pdb.write_text(
        "\n".join(
            [
                "ATOM  10000  C   LIG A   1       1.000   2.000   3.000  1.00  0.00           C",
                "ATOM  10001  O   LIG A   1       2.200   2.000   3.000  1.00  0.00           O",
                "CONECT1000010001",
                "END",
            ]
        )
        + "\n"
    )
    c_atoms, c_bonds = parse_pdb(conect_pdb)
    assert len(c_atoms) == 2
    assert c_bonds == {(10000, 10001)}


@pytest.mark.parametrize("count", [0, 4, 6, 8])
def test_charmm_psf_requires_exact_bond_count(tmp_path: Path, count: int):
    fixture = Path(__file__).parent / "fixtures/charmm/pme-mini.psf"
    psf = tmp_path / "bonds.psf"
    psf.write_text(fixture.read_text().replace("7 !NBOND", f"{count} !NBOND"))
    with pytest.raises(TopologyImportError, match="charmm_malformed_psf_nbond") as error:
        _read_charmm_psf(psf)
    assert error.value.path == psf
    assert error.value.section == "!NBOND"
    assert error.value.line_number == next(
        i for i, line in enumerate(psf.read_text().splitlines(), 1) if "!NBOND" in line
    )


def test_charmm_rejects_incomplete_urey_bradley_parameters(tmp_path: Path):
    params = tmp_path / "angles.prm"
    params.write_text("ANGLES\nNH1 CT1 C 50.0 110.0 5.0 ! missing distance\nEND\n")
    with pytest.raises(TopologyImportError, match="charmm_malformed_angle_parameters") as error:
        _read_charmm_parameters(params)
    assert error.value.path == params
    assert error.value.section == "ANGLES"
    assert error.value.line_number == 2


def test_charmm_psf_canonical_2g14_6_preserves_leading_negative_charge_sign(tmp_path: Path):
    # Canonical standard PSF: (I8,1X,A4,1X,A4,1X,A4,1X,A4,1X,A4,2G14.6,I8) -> charge at [33:47].
    std_atom1 = (
        f"{1:8d} {'':4s} {'1':<4s} {'TIP3':<4s} {'OH2':<4s} {'CG2O':<4s}"
        f"{'-0.8340000E+00':>14s}{'15.9994000E+00':>14s}{0:8d}"
    )
    std_atom2 = (
        f"{2:8d} {'':4s} {'1':<4s} {'TIP3':<4s} {'H1':<4s} {'HGP1':<4s}"
        f"{'0.41700000E+00':>14s}{'1.00800000E+00':>14s}{0:8d}"
    )
    assert std_atom1[33] == "-"
    std_psf = tmp_path / "std_2g14.psf"
    std_psf.write_text(f"PSF\n\n       2 !NATOM\n{std_atom1}\n{std_atom2}\n")
    parsed_std = _read_charmm_psf(std_psf)
    assert parsed_std.atoms[0].charge == pytest.approx(-0.834)
    assert parsed_std.atoms[0].mass == pytest.approx(15.9994)

    # Canonical EXT PSF: (I10,1X,A8,1X,A8,1X,A8,1X,A8,1X,A8,2G14.6,I8) -> charge at [55:69].
    ext_atom1 = (
        f"{1:10d} {'':8s} {'1':<8s} {'TIP3':<8s} {'OH2':<8s} {'CG2O1234':<8s}"
        f"{'-1.2345678E+00':>14s}{'15.9994000E+00':>14s}{0:8d}"
    )
    assert ext_atom1[55] == "-"
    ext_psf = tmp_path / "ext_2g14.psf"
    ext_psf.write_text(f"PSF EXT\n\n       1 !NATOM\n{ext_atom1}\n")
    parsed_ext = _read_charmm_psf(ext_psf)
    assert parsed_ext.atoms[0].charge == pytest.approx(-1.2345678)
    assert parsed_ext.atoms[0].mass == pytest.approx(15.9994)


def test_amber_wide_free_format_tokens_and_malformed_float_restart_headers(tmp_path: Path):
    from mlx_atomistic.prep._amber_io import _numeric_or_split_values

    # Wide free-format tokens must never be cleaved into two numbers.
    assert _numeric_or_split_values("   100000000", "%FORMAT(10I8)") == ["100000000"]
    assert _numeric_or_split_values("  1.000000000000000e-05", "%FORMAT(5E16.8)") == [
        "1.000000000000000e-05"
    ]

    # Malformed float headers in AMBER restarts must fail closed instead of slicing at width 5.
    for bad_header in ("12345.678", "100000E+01"):
        with pytest.raises(ValueError):
            parse_amber_restart_header_atom_count(bad_header)


def test_parmed_charmm_14_exceptions_match_native_charmm_importer(tmp_path: Path):
    pytest.importorskip("parmed")
    from mlx_atomistic.prep.topology_import import import_charmm_with_parmed

    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "charmm"
    psf = fixture_dir / "pme-mini.psf"
    rtf = fixture_dir / "pme-mini.rtf"
    pdb = fixture_dir / "pme-mini.pdb"
    prm_lines = [
        "NH1 O -0.1000 3.0000" if line.split()[:2] == ["NH1", "O"] else line
        for line in (fixture_dir / "pme-mini.prm").read_text().splitlines()
    ]
    prm = tmp_path / "pme-no-distinct-nbfix.prm"
    prm.write_text("\n".join(prm_lines) + "\n")

    native = import_charmm_psf(psf_path=psf, params=prm, coords_path=pdb)
    via_parmed = import_charmm_with_parmed(psf_path=psf, params=[rtf, prm], coords_path=pdb)

    np.testing.assert_allclose(via_parmed.cell_lengths, native.cell_lengths, rtol=1e-5, atol=1e-6)

    assert (
        via_parmed.nonbonded_exception_pairs.tolist() == native.nonbonded_exception_pairs.tolist()
    )
    np.testing.assert_allclose(
        via_parmed.nonbonded_exception_charge_product,
        native.nonbonded_exception_charge_product,
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        via_parmed.nonbonded_exception_sigma,
        native.nonbonded_exception_sigma,
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        via_parmed.nonbonded_exception_epsilon,
        native.nonbonded_exception_epsilon,
        rtol=1e-5,
        atol=1e-6,
    )


def test_pdb_hybrid36_boundaries_and_conect_hybrid36(tmp_path: Path):
    from mlx_atomistic.prep._parsing import format_pdb_field_hybrid36, parse_pdb_int_hybrid36

    assert format_pdb_field_hybrid36(100000, 5) == "A0000"
    assert parse_pdb_int_hybrid36("A0000") == 100000
    assert format_pdb_field_hybrid36(43770016, 5) == "a0000"
    assert parse_pdb_int_hybrid36("a0000") == 43770016
    assert format_pdb_field_hybrid36(-1, 4) == "  -1"
    assert parse_pdb_int_hybrid36("  -1") == -1
    assert len(format_pdb_field_hybrid36(-1000, 4)) == 4

    h36_pdb = tmp_path / "h36_conect.pdb"
    h36_pdb.write_text(
        "\n".join(
            [
                "ATOM  A0000  C   LIG A  -1       1.000   2.000   3.000  1.00  0.00           C",
                "ATOM  A0001  O   LIG A  -1       2.200   2.000   3.000  1.00  0.00           O",
                "CONECTA0000A0001",
                "END",
            ]
        )
        + "\n"
    )
    atoms, bonds = parse_pdb(h36_pdb)
    assert [a.serial for a in atoms] == [100000, 100001]
    assert [a.resid for a in atoms] == [-1, -1]
    assert bonds == {(100000, 100001)}
