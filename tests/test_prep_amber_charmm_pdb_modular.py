"""Targeted regression tests for modular AMBER, CHARMM, and PDB parsers."""

from __future__ import annotations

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


def test_charmm_crd_handles_high_resno_glued_coords_overflow_stars_and_ext():
    # Standard 3F10.5 with glued atomno+resno (`3500010000`), `*****` overflow, and <= -100 coords.
    std_lines = [
        "* title comment",
        "*",
        "    2",
        "3500010000 TIP3 OH2  -10.12345-102.34567  15.67890 1    1      0.00000",
        "*****10001 TIP3 H1   1000.12345   2.50000  -3.25000 1    1      0.00000",
    ]
    # Note `1000.12345` is 10 chars (`F10.5` max positive before 10000): `"1000.12345"`
    std_lines[4] = "*****10001 TIP3 H1  1000.12345   2.50000  -3.25000 1    1      0.00000"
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
