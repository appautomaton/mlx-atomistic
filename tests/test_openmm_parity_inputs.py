"""Import, routing and report checks of the OpenMM parity scripts.

None of these tests needs OpenMM, so they run in the pull-request lane. The numerical
comparisons are in ``test_openmm_mlx_parity.py``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    # The command-line script imports the helper by its plain name, so load the helper
    # first and register each module under its own name. test_openmm_mlx_parity.py loads
    # some of the same scripts, so reuse a loaded one.
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_HELPER = _load_script("openmm_mlx_parity")
_CLI = _load_script("run_openmm_mlx_parity")
_CHARGED = _load_script("run_charged_pme_parity")

DEFAULT_CHARMM_FIXTURE = _HELPER.DEFAULT_CHARMM_FIXTURE
DEFAULT_GROMACS_FIXTURE = _HELPER.DEFAULT_GROMACS_FIXTURE
PMEParityConfig = _HELPER.PMEParityConfig
require_analytic_virial_components = _HELPER.require_analytic_virial_components
run_amber_openmm_mlx_parity = _HELPER.run_amber_openmm_mlx_parity


def _read_report_json(out_dir: Path) -> dict:
    return json.loads((out_dir / _HELPER.REPORT_NAME).read_text())


def _require_default_fixture() -> tuple[Path, Path]:
    prmtop, coords = _HELPER.default_amber_fixture_paths()
    assert prmtop.exists(), f"tracked AMBER parity prmtop is missing: {prmtop}"
    assert coords.exists(), f"tracked AMBER parity coordinates are missing: {coords}"
    return prmtop, coords


def test_analytic_virial_component_map_fails_closed():
    with pytest.raises(
        ValueError,
        match="missing analytic virial components: coulomb_background",
    ):
        require_analytic_virial_components(
            {"coulomb_real": 1.0},
            required=("coulomb_real", "coulomb_background"),
        )


def test_default_amber_fixture_paths_are_present():
    prmtop, coords = _require_default_fixture()

    assert prmtop.exists()
    assert coords.exists()


def test_charmm_and_gromacs_cli_fixture_routing_uses_format_defaults():
    charmm_args = _CLI._parse_args(["--source-kind", "charmm"])
    psf, params, openmm_params, coords, fixture = _CLI._charmm_fixture_paths(charmm_args)
    expected_psf, expected_prm, expected_rtf, expected_coords = (
        _HELPER.default_charmm_fixture_paths()
    )

    assert fixture == DEFAULT_CHARMM_FIXTURE
    assert psf == expected_psf
    assert params == (expected_prm,)
    assert openmm_params == (expected_rtf, expected_prm)
    assert coords == expected_coords

    gromacs_args = _CLI._parse_args(["--source-kind", "gromacs"])
    top, gro, fixture = _CLI._gromacs_fixture_paths(gromacs_args)
    expected_top, expected_gro = _HELPER.default_gromacs_fixture_paths()

    assert fixture == DEFAULT_GROMACS_FIXTURE
    assert top == expected_top
    assert gro == expected_gro


def test_cli_run_report_routes_charmm_and_gromacs(monkeypatch, tmp_path: Path):
    routed: list[tuple[str, dict]] = []
    charmm_sentinel = object()
    gromacs_sentinel = object()

    def fake_charmm(**kwargs):
        routed.append(("charmm", kwargs))
        return charmm_sentinel

    def fake_gromacs(**kwargs):
        routed.append(("gromacs", kwargs))
        return gromacs_sentinel

    monkeypatch.setattr(_CLI, "run_charmm_openmm_mlx_parity", fake_charmm)
    monkeypatch.setattr(_CLI, "run_gromacs_openmm_mlx_parity", fake_gromacs)

    charmm_args = _CLI._parse_args(
        ["--source-kind", "charmm", "--out", str(tmp_path / "charmm")]
    )
    assert _CLI._run_report(charmm_args) is charmm_sentinel
    assert routed[-1][0] == "charmm"
    assert routed[-1][1]["fixture"] == DEFAULT_CHARMM_FIXTURE
    assert routed[-1][1]["params"]
    assert routed[-1][1]["openmm_params"]

    gromacs_args = _CLI._parse_args(
        ["--source-kind", "gromacs", "--out", str(tmp_path / "gromacs")]
    )
    assert _CLI._run_report(gromacs_args) is gromacs_sentinel
    assert routed[-1][0] == "gromacs"
    assert routed[-1][1]["fixture"] == DEFAULT_GROMACS_FIXTURE
    assert routed[-1][1]["top_path"].name.endswith(".top")
    assert routed[-1][1]["gro_path"].name.endswith(".gro")


def test_openmm_component_mapping_covers_charmm_and_gromacs_force_classes():
    assert _HELPER._openmm_component_name("CMAPTorsionForce") == "charmm_cmap"
    assert _HELPER._openmm_component_name("RBTorsionForce") == "rb_dihedral"
    assert _HELPER._openmm_component_name("CustomTorsionForce") == "torsion"
    assert _HELPER._openmm_component_name("CustomNonbondedForce") == "nonbonded"
    assert (
        _HELPER._openmm_component_name(
            "HarmonicBondForce",
            source_kind="charmm",
            occurrence=1,
            expected_component_counts={"urey_bradley": 1},
        )
        == "urey_bradley"
    )
    assert (
        _HELPER._openmm_component_name(
            "HarmonicBondForce",
            source_kind="amber",
            occurrence=1,
            expected_component_counts={"urey_bradley": 1},
        )
        is None
    )
    assert (
        _HELPER._openmm_component_name(
            "HarmonicBondForce",
            source_kind="charmm",
            occurrence=1,
            expected_component_counts={"urey_bradley": 0},
        )
        is None
    )
    assert (
        _HELPER._openmm_component_name(
            "HarmonicBondForce",
            source_kind="charmm",
            occurrence=2,
            expected_component_counts={"urey_bradley": 1},
        )
        is None
    )


@pytest.mark.parametrize("source", ["charmm", "gromacs"])
def test_no_cutoff_parity_ignores_the_coordinate_file_box(source, monkeypatch, tmp_path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact

    def stop_before_reference(**kwargs):
        raise RuntimeError("stop before the external evaluation")

    monkeypatch.setattr(_HELPER, f"_evaluate_openmm_{source}", stop_before_reference)
    if source == "charmm":
        psf, prm, _, coords = _HELPER.default_charmm_fixture_paths()
        report = _HELPER.run_charmm_openmm_mlx_parity(
            psf_path=psf, params=[prm], coords_path=coords, out_dir=tmp_path
        )
    else:
        top, gro = _HELPER.default_gromacs_fixture_paths()
        report = _HELPER.run_gromacs_openmm_mlx_parity(
            top_path=top, gro_path=gro, out_dir=tmp_path
        )

    assert report.openmm_nonbonded_method == "NoCutoff"
    assert report.status == "blocked"
    assert "stop before the external evaluation" in report.blockers[0]
    assert report.artifact_readiness["status"] == "ready"
    artifact = load_prepared_mlx_artifact(tmp_path / "prepared", require_production=True)
    assert artifact.cell is None
    assert artifact.metadata["compatibility_report"]["periodic_box_present"] is False


@pytest.mark.parametrize("assignment_order", [4, 5])
def test_pme_parity_helpers_preserve_assignment_order(tmp_path: Path, assignment_order: int):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system

    config = PMEParityConfig(
        mesh_shape=(8, 8, 8),
        real_cutoff_angstrom=5.0,
        cell_lengths_angstrom=(12.0, 12.0, 12.0),
        assignment_order=assignment_order,
    )
    prepared = _HELPER._with_pme_artifact_settings(synthetic_prepared_system(), config)
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path)
    readiness = _HELPER._pme_readiness(artifact, config)

    assert prepared.metadata.pme_config["assignment_order"] == assignment_order
    assert int(prepared.pme_assignment_order[0]) == assignment_order
    assert artifact.metadata["pme_config"]["assignment_order"] == assignment_order
    assert int(artifact.arrays["pme_assignment_order"][0]) == assignment_order
    assert readiness["assignment_order"] == assignment_order
    assert readiness["runtime_envelope"]["assignment"] == (
        f"cardinal_b_spline_order_{assignment_order}"
    )


def test_amber_parity_fixture_can_opt_into_pme_assignment_order_metadata(tmp_path: Path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop, coords = _require_default_fixture()
    config = PMEParityConfig(
        mesh_shape=(16, 16, 16),
        real_cutoff_angstrom=5.0,
        cell_lengths_angstrom=(18.0, 19.0, 20.0),
        assignment_order=4,
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    prepared = _HELPER._with_pme_artifact_settings(prepared, config)
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    readiness = _HELPER._pme_readiness(artifact, config)

    assert artifact.metadata["source"]["kind"] == "amber"
    assert artifact.metadata["pme_config"]["assignment_order"] == 4
    assert int(artifact.arrays["pme_assignment_order"][0]) == 4
    assert artifact.metadata["compatibility_report"]["periodic_box_present"] is True
    assert readiness["status"] == "ready"
    assert readiness["assignment_order"] == 4


def test_amber_pme_override_clears_stale_cell_matrix_metadata(tmp_path: Path):
    from dataclasses import replace

    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop, coords = _require_default_fixture()
    stale_matrix = np.asarray(
        [
            [31.0, 0.0, 0.0],
            [2.0, 32.0, 0.0],
            [0.5, 1.0, 33.0],
        ],
        dtype=np.float32,
    )
    config = PMEParityConfig(
        mesh_shape=(16, 16, 16),
        real_cutoff_angstrom=5.0,
        cell_lengths_angstrom=(18.0, 19.0, 20.0),
        assignment_order=4,
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    prepared = replace(
        prepared,
        cell_lengths=np.linalg.norm(stale_matrix, axis=1).astype(np.float32),
        cell_matrix=stale_matrix,
    )
    prepared = _HELPER._with_pme_artifact_settings(prepared, config)
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)

    assert prepared.cell_matrix.size == 0
    assert artifact.arrays["cell_matrix"].size == 0
    np.testing.assert_allclose(artifact.arrays["cell_lengths"], [18.0, 19.0, 20.0])
    assert artifact.metadata["pme_config"]["assignment_order"] == 4


def test_amber_parity_returns_blocked_report_for_unsupported_import(tmp_path: Path):
    prmtop = tmp_path / "unsupported.prmtop"
    coords = tmp_path / "unsupported.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_CCOEF
%FORMAT(5E16.8)
  1.00000000E+00
"""
    )
    coords.write_text(
        """unsupported
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    report = run_amber_openmm_mlx_parity(
        prmtop_path=prmtop,
        coords_path=coords,
        out_dir=tmp_path / "out",
    )

    assert report.status == "blocked"
    assert not report.passed
    assert report.blockers == ("unsupported_terms:amber_12_6_4_lj",)
    assert report.unsupported_terms == ("amber_12_6_4_lj",)
    assert report.platform_evidence["status"] == "blocked"
    assert report.platform_evidence["metrics"]["blocker"] == "unsupported_terms:amber_12_6_4_lj"
    payload = _read_report_json(tmp_path / "out")
    assert payload["status"] == "blocked"
    assert payload["blockers"] == list(report.blockers)


def test_amber_negative_water_oh_pair_with_zero_lj_is_allowed(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import (
        _amber_allowed_negative_lj_pair_policy,
        _amber_lj_type_pair_parameters,
        _read_amber_prmtop,
    )

    prmtop = tmp_path / "water-negative-lj.prmtop"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       2
%FLAG ATOM_NAME
%FORMAT(20a4)
O   H1
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
OW  HW
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
WAT
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1      -1      -1       3
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  5.81935564E+05  0.00000000E+00  0.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  5.94825035E+02  0.00000000E+00  0.00000000E+00
%FLAG HBOND_ACOEF
%FORMAT(5E16.8)
  0.00000000E+00
%FLAG HBOND_BCOEF
%FORMAT(5E16.8)
  0.00000000E+00
"""
    )

    topology = _read_amber_prmtop(prmtop)

    assert _amber_lj_type_pair_parameters(topology, 1, 2) == (1.0, 0.0)
    assert _amber_lj_type_pair_parameters(topology, 2, 1) == (1.0, 0.0)
    policy = _amber_allowed_negative_lj_pair_policy(topology)
    assert policy["status"] == "allowed_zero_lj_water_pairs"
    assert len(policy["affected_type_pairs"]) == 2


def test_amber_negative_non_water_pair_still_blocks(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import (
        TopologyImportError,
        _amber_lj_type_pair_parameters,
        _read_amber_prmtop,
    )

    prmtop = tmp_path / "non-water-negative-lj.prmtop"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       2
%FLAG ATOM_NAME
%FORMAT(20a4)
O   H1
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
OW  HW
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
ALA
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1      -1      -1       3
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  5.81935564E+05  0.00000000E+00  0.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  5.94825035E+02  0.00000000E+00  0.00000000E+00
"""
    )

    topology = _read_amber_prmtop(prmtop)

    with pytest.raises(TopologyImportError, match="amber_10_12_nonbonded"):
        _amber_lj_type_pair_parameters(topology, 1, 2)


def test_amber_parity_reports_unsupported_terms_for_malformed_exclusions(tmp_path: Path):
    prmtop = tmp_path / "bad-exclusions.prmtop"
    coords = tmp_path / "bad-exclusions.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
       1
%FLAG EXCLUDED_ATOMS_LIST
%FORMAT(10I8)
       2
"""
    )
    coords.write_text(
        """bad exclusions
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    report = run_amber_openmm_mlx_parity(
        prmtop_path=prmtop,
        coords_path=coords,
        out_dir=tmp_path / "out",
    )

    assert report.status == "blocked"
    assert report.blockers == ("unsupported_terms:amber_malformed_exclusions",)
    assert report.unsupported_terms == ("amber_malformed_exclusions",)
    assert report.platform_evidence["metrics"]["blocker"] == (
        "unsupported_terms:amber_malformed_exclusions"
    )


def test_amber_parity_reports_unsupported_terms_for_invalid_atom_index(tmp_path: Path):
    prmtop = tmp_path / "bad-atom-index.prmtop"
    coords = tmp_path / "bad-atom-index.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       6       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  1.00000000E+00
"""
    )
    coords.write_text(
        """bad atom index
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    report = run_amber_openmm_mlx_parity(
        prmtop_path=prmtop,
        coords_path=coords,
        out_dir=tmp_path / "out",
    )

    assert report.status == "blocked"
    assert report.blockers == ("unsupported_terms:amber_malformed_bond_parameters",)
    assert report.unsupported_terms == ("amber_malformed_bond_parameters",)
    assert report.platform_evidence["metrics"]["blocker"] == (
        "unsupported_terms:amber_malformed_bond_parameters"
    )


def test_amber_parity_reports_unsupported_terms_for_atom_array_mismatch(tmp_path: Path):
    prmtop = tmp_path / "bad-atom-arrays.prmtop"
    coords = tmp_path / "bad-atom-arrays.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
H
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
"""
    )
    coords.write_text(
        """bad atom arrays
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    report = run_amber_openmm_mlx_parity(
        prmtop_path=prmtop,
        coords_path=coords,
        out_dir=tmp_path / "out",
    )

    assert report.status == "blocked"
    assert report.blockers == ("unsupported_terms:amber_malformed_atom_arrays",)
    assert report.unsupported_terms == ("amber_malformed_atom_arrays",)
    assert report.platform_evidence["metrics"]["blocker"] == (
        "unsupported_terms:amber_malformed_atom_arrays"
    )


def test_amber_parity_reports_unsupported_terms_for_malformed_restart_number(
    tmp_path: Path,
):
    prmtop = tmp_path / "bad-restart-number.prmtop"
    coords = tmp_path / "bad-restart-number.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
"""
    )
    coords.write_text(
        """bad restart number
    2
  0.0000000  bad-token  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    report = run_amber_openmm_mlx_parity(
        prmtop_path=prmtop,
        coords_path=coords,
        out_dir=tmp_path / "out",
    )

    assert report.status == "blocked"
    assert report.blockers == ("unsupported_terms:amber_malformed_topology",)
    assert report.unsupported_terms == ("amber_malformed_topology",)
    assert report.platform_evidence["metrics"]["blocker"] == (
        "unsupported_terms:amber_malformed_topology"
    )


def test_pme_parity_helper_rejects_non_integer_assignment_order():
    from mlx_atomistic.prep.io import synthetic_prepared_system

    config = PMEParityConfig(assignment_order=2.5)

    with pytest.raises(ValueError, match="assignment_order must be one of 2, 4, or 5"):
        _HELPER._with_pme_artifact_settings(synthetic_prepared_system(), config)


def test_charged_pme_missing_inputs_write_blocked_report(tmp_path: Path):
    out = tmp_path / "out"

    payload = _CHARGED.run_charged_pme_parity(
        mlx_prepared=tmp_path / "missing-prepared",
        amber_prmtop=tmp_path / "missing.prmtop",
        amber_coordinates=tmp_path / "missing.inpcrd",
        replicas=(1, 1, 1),
        platform_name="Reference",
        out=out,
    )

    assert payload["status"] == "blocked"
    assert payload["passed"] is False
    assert payload["fixture"] == "amber20_dhfr_jac_pme"
    assert len(payload["blockers"]) == 4
    assert (out / _CHARGED.REPORT_NAME).exists()


def test_missing_fixture_returns_exact_blocker(tmp_path: Path):
    report = run_amber_openmm_mlx_parity(
        prmtop_path=tmp_path / "missing.prmtop",
        coords_path=tmp_path / "missing.inpcrd",
        out_dir=tmp_path / "out",
    )

    assert report.status == "blocked"
    assert not report.passed
    assert report.blockers == (f"missing AMBER prmtop: {tmp_path / 'missing.prmtop'}",)
    assert report.reference_engine == "openmm"
    assert report.platform_evidence["status"] == "blocked"
    assert report.platform_evidence["finite_outputs"] is False
    payload = _read_report_json(tmp_path / "out")
    assert payload["status"] == "blocked"
    assert payload["blockers"] == list(report.blockers)
