"""Structure record of the 7PNN chromophore and its comparison with PySCF."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import prepare_mvenus_q0_reference as q0

WATER_EVIDENCE = q0.DEFAULT_RECORD.with_name("water_rhf_comparison.json")


@pytest.fixture
def record() -> dict[str, Any]:
    return json.loads(q0.DEFAULT_RECORD.read_text(encoding="utf-8"))


def _pdb_line(serial: int, name: str, residue: str, resid: int, xyz: Any, element: str) -> str:
    padded = name if len(name) == 4 else f" {name:<3s}"
    x, y, z = xyz
    return (
        f"HETATM{serial:5d} {padded} {residue} A{resid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        f"  1.00 10.00          {element:>2s}"
    )


def _write_sources(record: dict[str, Any], folder: Path) -> tuple[Path, Path]:
    """Write the deposited atoms of the record and their neighbors as two small PDB files."""

    upstream, downstream = record["cuts"]
    removed = record["removed_hydrogen"]
    atoms = [atom for atom in record["atoms"] if atom["origin"] == "deposited"]
    files = []
    for name_key in ("pdb_name", "clean_name"):
        lines = [_pdb_line(963, "C", "LEU", 65, upstream["host_position_angstrom"], "C")]
        lines += [
            _pdb_line(
                atom["pdb_serial"],
                atom[name_key],
                "CR2",
                66,
                atom["position_angstrom"],
                atom["element"],
            )
            for atom in atoms
        ]
        if name_key == "pdb_name":
            lines.append(_pdb_line(1009, "HOH", "CR2", 66, removed["position_angstrom"], "H"))
        lines.append(_pdb_line(1010, "N", "LEU", 67, downstream["host_position_angstrom"], "N"))
        lines += ["CONECT  963  980", "CONECT  989 1010", "CONECT  998 1009"]
        path = folder / f"{name_key}.pdb"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        files.append(path)
    return files[0], files[1]


def test_record_describes_the_capped_phenolate(record: dict[str, Any]) -> None:
    q0.validate_record(record)
    # Pins every coordinate. The test on the real 7PNN files shows that they give this record.
    pinned = "41a29ab7a647e2d80ceeb152e54528054c6f2641d2fa256401d42ee73ec00322"
    assert record["record_sha256"] == pinned
    atoms = record["atoms"]
    names = [atom.get("pdb_name") for atom in atoms]
    positions = np.array([atom["position_angstrom"] for atom in atoms])
    assert [atom["origin"] for atom in atoms].count("deposited") == 29
    assert [atom.get("pdb_serial") for atom in atoms[:29]] == list(range(980, 1009))
    assert [(names[cut["q0_atom"]], cut["host"]) for cut in record["cuts"]] == [
        ("N1", "LEU A65 C"),
        ("C3", "LEU A67 N"),
    ]
    # Independent bond lengths, in Angstrom.
    for cut, expected in zip(record["cuts"], (1.01, 1.09), strict=True):
        length = np.linalg.norm(positions[cut["link_atom"]] - positions[cut["q0_atom"]])
        assert length == pytest.approx(expected, abs=1e-8)
        host = np.array(cut["host_position_angstrom"])
        assert np.linalg.norm(host - positions[cut["q0_atom"]]) == pytest.approx(1.425, abs=1e-3)
    distances = np.linalg.norm(positions[:, None] - positions[None], axis=2)
    assert np.min(distances[np.triu_indices(31, 1)]) > 1.0
    # The deposited model has a phenol, whose hydrogen is missing here.
    removed = np.array(record["removed_hydrogen"]["position_angstrom"])
    assert np.linalg.norm(removed - positions[names.index("OH")]) == pytest.approx(0.993, abs=1e-3)
    assert (record["charge"], record["spin"]) == (-1, 0)
    assert record["frozen_core_orbitals"]["count"] == 19


def test_setup_of_this_package_has_the_expected_size(record: dict[str, Any]) -> None:
    values = q0.mlx_values(record, solve=False)
    assert {name: values[name] for name in record["expected"]} == {
        "n_atoms": 31,
        "n_electrons": 136,
        "n_ao": 326,
    }
    assert values["n_aux"] == 1653 and values["spherical"]
    charges = np.array([{"H": 1, "C": 6, "N": 7, "O": 8}[a["element"]] for a in record["atoms"]])
    positions = np.array([a["position_angstrom"] for a in record["atoms"]]) / 0.529177210903
    pairs = np.triu_indices(31, 1)
    distances = np.linalg.norm(positions[:, None] - positions[None], axis=2)
    repulsion = np.sum((np.outer(charges, charges))[pairs] / distances[pairs])
    assert values["nuclear_repulsion"] == pytest.approx(repulsion, abs=1e-9)


def test_edited_records_are_refused(record: dict[str, Any]) -> None:
    moved = copy.deepcopy(record)
    moved["atoms"][0]["position_angstrom"][0] += 1e-3
    with pytest.raises(ValueError, match="record_sha256"):
        q0.validate_record(moved)
    # A new checksum does not hide a link hydrogen that no longer fits its bond.
    with pytest.raises(ValueError, match="not on its cut bond"):
        q0.validate_record(q0.seal_record(moved))


def test_preparation_checks_the_two_sources(record: dict[str, Any], tmp_path: Path) -> None:
    deposited, clean = _write_sources(record, tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        q0.prepare_record(deposited, clean)
    rebuilt = q0.prepare_record(deposited, clean, check_source=False)
    for key in ("atoms", "cuts", "removed_hydrogen", "charge", "method"):
        assert rebuilt[key] == record[key]

    text = {path: path.read_text(encoding="utf-8") for path in (deposited, clean)}
    for path, old, new, message in (
        (clean, "  20.888  31.519", "  20.889  31.519", "CA1 does not match"),
        (clean, " CZ  CR2", " CX  CR2", "atoms differ"),
        (deposited, "CONECT  989 1010\n", "", "peptide cuts"),
        (deposited, "  1.00 10.00", "  0.50 10.00", "fully occupied"),
        (deposited, "HOH CR2", "HOX CR2", "no phenol hydrogen"),
        (deposited, "CONECT  963  980", "CONECT  963  980  982", "peptide cuts"),
    ):
        changed = text[path].replace(old, new)
        assert changed != text[path]
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            q0.prepare_record(deposited, clean, check_source=False)
        path.write_text(text[path], encoding="utf-8")


def test_no_solver_starts_after_a_failed_setup_check(
    record: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[bool] = []
    values = {**q0.mlx_values(record, solve=False), "n_ao": 325}

    def other_basis(_: dict[str, Any], *, solve: bool) -> dict[str, Any]:
        calls.append(solve)
        return values

    monkeypatch.setattr(q0, "run_pyscf", other_basis)
    with pytest.raises(ValueError, match="n_ao: expected 326"):
        q0.compare(record, solve=True)
    assert calls == [False]


def test_comparison_reports_disagreement(
    record: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    values = q0.mlx_values(record, solve=False)
    solved = {"converged": True, "total_energy": -1.0, "occupied_energies": [-0.5, -0.4]}
    monkeypatch.setattr(q0, "mlx_values", lambda _, solve: {**values, **solved})

    def run(**changes: Any) -> dict[str, Any]:
        monkeypatch.setattr(q0, "run_pyscf", lambda _, solve: {**values, **solved, **changes})
        return q0.compare(record, solve=True)

    assert run()["within_tolerance"]
    lower = run(total_energy=-1.0 - 2e-8)
    assert not lower["within_tolerance"]
    # The sign is this package minus PySCF.
    assert lower["differences"]["total_energy"]["signed"] == pytest.approx(2e-8, rel=1e-6)
    orbital = run(occupied_energies=[-0.5, -0.4 + 2e-6])["differences"]["occupied_energies"]
    assert orbital["signed"] == pytest.approx(-2e-6) and not orbital["within_tolerance"]
    for name, value in (
        ("spin", 2),
        ("charge", 0),
        ("geometry_sha256", "other atom order"),
        ("basis_sha256", "other contraction"),
        ("aux_basis_sha256", "other fitting basis"),
    ):
        with pytest.raises(ValueError, match=name):
            run(**{name: value})
    with pytest.raises(ValueError, match="nuclear repulsion differs"):
        run(nuclear_repulsion=values["nuclear_repulsion"] + 1e-8)
    with pytest.raises(RuntimeError, match="PySCF RHF did not converge"):
        run(converged=False)


def _water() -> dict[str, Any]:
    """Return a tiny molecule for the solver route. Q0 itself is too large for a test."""

    record = json.loads(q0.DEFAULT_RECORD.read_text(encoding="utf-8"))
    return q0.seal_record(
        {
            **{name: record[name] for name in ("schema", "method", "bohr_to_angstrom")},
            "source": {"name": "water test geometry, not from 7PNN"},
            "charge": 0,
            "spin": 0,
            "expected": {"n_atoms": 3, "n_electrons": 10, "n_ao": 24},
            "atoms": [
                {"element": "O", "position_angstrom": [0.0, 0.0, 0.0]},
                {"element": "H", "position_angstrom": [0.0, 0.757, 0.587]},
                {"element": "H", "position_angstrom": [0.0, -0.757, 0.587]},
            ],
            "cuts": [],
        }
    )


@pytest.fixture
def water_evidence() -> dict[str, Any]:
    """Evidence with energies that PySCF computed for `_water`."""

    return json.loads(WATER_EVIDENCE.read_text(encoding="utf-8"))


def test_stored_pyscf_energies_check_this_package_without_pyscf(
    water_evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(q0, "run_pyscf", lambda *_, **__: pytest.fail("PySCF was called"))
    water = _water()
    fresh = q0.compare(water, solve=True, reuse=water_evidence)
    assert fresh["within_tolerance"], fresh["differences"]
    assert fresh["pyscf"] == water_evidence["pyscf"]
    assert fresh["pyscf_reused_from"] == water_evidence["record_sha256"]
    q0.verify_evidence(fresh, water)

    # A change of the quantum chemistry code makes only the energies of this package stale.
    monkeypatch.setattr(q0, "_package_sha256", lambda: "changed code")
    with pytest.raises(ValueError, match="energies are stale.*--reuse"):
        q0.verify_evidence(fresh, water)
    again = q0.compare(water, solve=True, reuse=fresh)
    q0.verify_evidence(again, water)


def test_mismatched_or_edited_evidence_is_refused(
    record: dict[str, Any], water_evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    water = _water()
    package = water_evidence["mlx_atomistic"]["package_sha256"]
    monkeypatch.setattr(q0, "_package_sha256", lambda: package)
    q0.verify_evidence(water_evidence, water)
    for refuse in (q0.verify_evidence, lambda e, r: q0.compare(r, solve=True, reuse=e)):
        with pytest.raises(ValueError, match="another structure"):
            refuse(water_evidence, record)
        edited = copy.deepcopy(water_evidence)
        edited["pyscf"]["total_energy"] += 1e-3
        with pytest.raises(ValueError, match="edited"):
            refuse(edited, water)
        unsolved = q0.seal_record({**water_evidence, "solved": False})
        with pytest.raises(ValueError, match="no energies"):
            refuse(unsolved, water)
    # A new checksum does not hide an energy that no longer fits the stored difference.
    with pytest.raises(ValueError, match="do not follow"):
        q0.verify_evidence(q0.seal_record(edited), water)

    with monkeypatch.context() as patch:
        patch.setitem(q0.TOLERANCES, "total_energy", 1e-3)
        with pytest.raises(ValueError, match="tolerances changed"):
            q0.verify_evidence(water_evidence, water)
        q0._require_reusable_reference(water_evidence, water)
    monkeypatch.setitem(q0.SOLVER_SETTINGS, "pyscf", {"conv_tol": 1e-6})
    with pytest.raises(ValueError, match="PySCF energies are stale"):
        q0.compare(water, solve=True, reuse=water_evidence)


def test_command_line_keeps_and_verifies_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    structure, output = tmp_path / "water.json", tmp_path / "evidence.json"
    structure.write_text(q0.format_record(_water()), encoding="utf-8")
    command = ["compare", "--structure", str(structure), "--solve"]
    command += ["--reuse", str(WATER_EVIDENCE), "--output", str(output)]
    assert q0.main(command) == 0
    assert q0.main(["verify", str(output), "--structure", str(structure)]) == 0
    assert "total_energy" in json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit):
        q0.main(command)
    assert "never overwritten" in capsys.readouterr().err


@pytest.mark.data
def test_real_7pnn_files_give_the_committed_record(record: dict[str, Any]) -> None:
    folder = Path(
        os.environ.get("MLX_ATOMISTIC_MVENUS_INPUTS", q0.ROOT / "results" / "mvenus" / "inputs")
    )
    deposited, clean = folder / "7PNN.pdb", folder / "7PNN_clean_anionic.pdb"
    if not (deposited.is_file() and clean.is_file()):
        pytest.skip(f"7PNN inputs not found in {folder}")
    rebuilt = q0.prepare_record(deposited, clean)
    assert q0.format_record(rebuilt) == q0.DEFAULT_RECORD.read_text(encoding="utf-8")


@pytest.mark.reference
def test_pyscf_agrees_on_the_q0_setup(record: dict[str, Any]) -> None:
    report = q0.compare(record)
    assert not report["solved"] and "total_energy" not in report["pyscf"]


@pytest.mark.reference
def test_pyscf_still_gives_the_stored_water_energies(water_evidence: dict[str, Any]) -> None:
    live = q0.compare(_water(), solve=True)
    assert live["within_tolerance"], live["differences"]
    stored = water_evidence["pyscf"]
    assert live["pyscf"]["total_energy"] == pytest.approx(stored["total_energy"], abs=1e-10)
    np.testing.assert_allclose(
        live["pyscf"]["occupied_energies"], stored["occupied_energies"], rtol=0.0, atol=1e-8
    )
