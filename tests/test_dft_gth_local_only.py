"""Focused tests for explicitly declared local-only GTH pseudopotentials."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic._session import model_contracts as session_model_contracts
from mlx_atomistic.dft import (
    GammaCenteredGrid,
    GTHProjectorChannel,
    NonlocalProjectorData,
    PeriodicDFTSystem,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    periodic_scf_calculation_contract,
    read_gth,
)
from mlx_atomistic.dft._periodic_artifact_contracts import _calculation_fingerprint
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint

_STANDALONE_LOCAL_H = (
    "Goedecker pseudopotential for H\n"
    "    1   1  070301 zatom,zion,pspdat\n"
    "10 11 -1 2 2001 0  pspcod,pspxc,lmax,lloc,mmax,r2well\n"
    "     0.20000000    2    -4.17890044     0.72446331  rloc nloc c1 c2\n"
    "    0  nnonloc\n"
)

_DATABASE_MIXED = (
    "H GTH-PBE-q1 GTH-PBE\n"
    "    1\n"
    "     0.20000000    2    -4.17890044     0.72446331\n"
    "    0\n"
    "He GTH-PBE-q2 GTH-PBE\n"
    "    2\n"
    "     0.20000000    2    -9.11202340     1.69836797\n"
    "    0\n"
    "C GTH-PBE-q4 GTH-PBE\n"
    "    2    2\n"
    "     0.33847124    2    -8.80367398     1.33921085\n"
    "    2\n"
    "     0.30257575    1     9.62248665\n"
    "     0.29150694    0\n"
)


def _local_h_pseudo(*, local_only: bool = True) -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.2,
        gth_coefficients=(-4.17890044, 0.72446331),
        gth_channels=(),
        gth_local_only=local_only,
    )


def _projecting_h_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.2,
        gth_coefficients=(-4.17890044, 0.72446331),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )


def test_gth_local_only_parser_accepts_standalone_and_database_entries(tmp_path: Path):
    standalone_path = tmp_path / "H-q1.gth"
    standalone_path.write_text(_STANDALONE_LOCAL_H)
    h_standalone = read_gth(standalone_path, element="H")
    assert h_standalone.gth_local_only is True
    assert h_standalone.gth_channels == ()
    assert h_standalone.nonlocal_projectors == ()
    assert h_standalone.nonlocal_available is False

    db_path = tmp_path / "GTH_POTENTIALS"
    db_path.write_text(_DATABASE_MIXED)
    h_db = read_gth(db_path, element="H", name="GTH-PBE-q1")
    he_db = read_gth(db_path, element="He", name="GTH-PBE-q2")
    c_db = read_gth(db_path, element="C", name="GTH-PBE-q4")

    assert h_db.gth_local_only is True and h_db.gth_channels == ()
    assert he_db.gth_local_only is True and he_db.gth_channels == ()
    assert c_db.gth_local_only is False and len(c_db.gth_channels) == 1
    assert c_db.nonlocal_available is True
    assert _pseudopotential_fingerprint(h_standalone) == _pseudopotential_fingerprint(h_db)

    # A positive channel count with zero usable projectors is not an explicit zero.
    pos_empty_standalone = tmp_path / "H-pos-empty.gth"
    pos_empty_standalone.write_text(
        "Goedecker pseudopotential for H\n"
        "    1   1  070301\n"
        "10 11 0 2 2001 0\n"
        "     0.20000000    2    -4.17890044     0.72446331\n"
        "    1\n"
        "     0.20000000    0\n"
    )
    parsed_pos_empty = read_gth(pos_empty_standalone, element="H")
    assert parsed_pos_empty.gth_channels == ()
    assert parsed_pos_empty.gth_local_only is False

    pos_empty_db = tmp_path / "GTH_POS_EMPTY"
    pos_empty_db.write_text(
        "H GTH-PBE-q1\n"
        "    1\n"
        "     0.20000000    2    -4.17890044     0.72446331\n"
        "    1\n"
        "     0.20000000    0\n"
        "He GTH-PBE-q2\n"
        "    2\n"
        "     0.20000000    2    -9.11202340     1.69836797\n"
        "    0\n"
    )
    parsed_db_pos_empty = read_gth(pos_empty_db, element="H", name="GTH-PBE-q1")
    assert parsed_db_pos_empty.gth_channels == ()
    assert parsed_db_pos_empty.gth_local_only is False
    assert read_gth(pos_empty_db, element="He", name="GTH-PBE-q2").gth_local_only is True


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n-1\n",
            "non-negative",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0 1\n",
            "unexpected numeric data",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 -1 2 2001 0\n"
            "0.2 2 -4.1 0.7\n0\n0.3 1 0.5\n",
            "unexpected trailing data",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n",
            "incomplete",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 -1\n",
            "non-negative",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 0 1.25\n",
            "zero-projector channel",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 2 1.0\n",
            "incomplete",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 1 1.0 2.0\n",
            "row length",
        ),
        (
            "Goedecker pseudopotential for C\n6 4 070301\n10 11 1 2 2001 0\n"
            "0.33 2 -8.8 1.3\n2\n0.3 1 9.6\n0.29 1 0.0\n",
            "spin-orbit",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 4 2 2001 0\n"
            "0.2 2 -4.1 0.7\n5\n",
            "unsupported GTH nonlocal channel count",
        ),
        (
            "Goedecker pseudopotential for H\n1 1 070301\n10 11 0 2 2001 0\n"
            "0.2 2 -4.1 0.7\n1\n0.2 4 1.0 0.0 0.0 0.0\n0.0 0.0 0.0\n0.0 0.0\n0.0\n",
            "unsupported GTH projector count",
        ),
    ],
)
def test_gth_standalone_parser_rejects_malformed_nonlocal_declarations(
    tmp_path: Path, body: str, match: str
):
    path = tmp_path / "H-bad.gth"
    path.write_text(body)
    with pytest.raises(ValueError, match=match):
        read_gth(path, element="H")


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n-1\n", "non-negative"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n0 0.3\n", "unexpected numeric data"),
        (
            "H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n0\n0.3 1 0.5\nHe GTH-PBE-q2\n2\n0.2 2 -9.1 1.7\n0\n",
            "unexpected trailing numeric data",
        ),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n1\n", "incomplete"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n1\n0.2 0 0.5\n", "zero-projector channel"),
        ("H GTH-PBE-q1\n1\n0.2 2 -4.1 0.7\n5\n", "unsupported GTH nonlocal channel count"),
    ],
)
def test_gth_database_parser_rejects_malformed_nonlocal_declarations(
    tmp_path: Path, body: str, match: str
):
    path = tmp_path / "GTH_BAD"
    path.write_text(body)
    with pytest.raises(ValueError, match=match):
        read_gth(path, element="H", name="GTH-PBE-q1")


def test_gth_local_only_invariants_and_identity_separation():
    marked = _local_h_pseudo(local_only=True)
    unmarked = _local_h_pseudo(local_only=False)
    projecting = _projecting_h_pseudo()

    with pytest.raises(TypeError, match="boolean"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            gth_local_only=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="valid only for GTH"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.UPF,
            valence_charge=1.0,
            local_grid=RadialGrid(np.array([0.0, 1.0]), np.array([0.0, 0.0])),
            gth_local_only=True,
        )
    with pytest.raises(ValueError, match="cannot carry nonlocal"):
        replace(projecting, gth_local_only=True)
    with pytest.raises(ValueError, match="cannot carry nonlocal"):
        PseudopotentialData(
            element="H",
            format=PseudopotentialFormat.GTH,
            valence_charge=1.0,
            gth_rloc=0.2,
            nonlocal_projectors=(NonlocalProjectorData(angular_momentum=0, coupling=0.5),),
            gth_local_only=True,
        )

    # Distinct system, calculation, and session identities separate marked from unmarked.
    assert _pseudopotential_fingerprint(marked) != _pseudopotential_fingerprint(unmarked)
    mesh = GammaCenteredGrid((1, 1, 1))
    positions = ((1.0, 1.0, 1.0), (3.0, 1.0, 1.0))
    sys_marked = PeriodicDFTSystem((6.0, 6.0, 6.0), (8, 8, 8), positions, marked)
    sys_unmarked = PeriodicDFTSystem((6.0, 6.0, 6.0), (8, 8, 8), positions, unmarked)
    assert sys_marked.fingerprint != sys_unmarked.fingerprint

    c_marked = periodic_scf_calculation_contract(sys_marked, cutoff_hartree=4.0, kpoint_mesh=mesh)
    c_unmarked = periodic_scf_calculation_contract(
        sys_unmarked, cutoff_hartree=4.0, kpoint_mesh=mesh
    )
    assert _calculation_fingerprint(c_marked) != _calculation_fingerprint(c_unmarked)
    assert c_marked["system"]["pseudopotentials"]["species"][0]["gth_local_only"] is True
    assert "gth_local_only" not in c_unmarked["system"]["pseudopotentials"]["species"][0]

    s_marked = session_model_contracts._pseudopotential(marked)
    s_unmarked = session_model_contracts._pseudopotential(unmarked)
    assert s_marked != s_unmarked and s_marked["gth_local_only"] is True
    assert "gth_local_only" not in s_unmarked

    # Mutating metadata does not alter identity or declaration.
    with_meta = replace(marked, metadata={"source_path": "/a", "name": "x"})
    fp_before = _pseudopotential_fingerprint(with_meta)
    assert with_meta.metadata is not None
    with_meta.metadata["source_path"] = "/b"
    with_meta.metadata["gth_local_only"] = False
    assert with_meta.gth_local_only is True
    assert _pseudopotential_fingerprint(with_meta) == fp_before

    # Existing valid projecting GTH hash and canonical payload remain byte-identical.
    legacy_digest = sha256()
    legacy_digest.update(b"mlx-atomistic.gth-nonlocal.v1\0")
    legacy_digest.update(b"H")
    legacy_digest.update(b"gth")
    legacy_digest.update(
        np.asarray([1.0, 0.2, -4.17890044, 0.72446331], dtype=np.float64).tobytes()
    )
    legacy_digest.update(np.asarray([0], dtype=np.int64).tobytes())
    legacy_digest.update(np.asarray([0.3], dtype=np.float64).tobytes())
    legacy_digest.update(np.asarray(((0.5,),), dtype=np.float64).tobytes())
    assert _pseudopotential_fingerprint(projecting) == legacy_digest.hexdigest()

    sys_proj = PeriodicDFTSystem((6.0, 6.0, 6.0), (8, 8, 8), positions, projecting)
    c_proj = periodic_scf_calculation_contract(sys_proj, cutoff_hartree=4.0, kpoint_mesh=mesh)
    assert "gth_local_only" not in c_proj["system"]["pseudopotentials"]["species"][0]
