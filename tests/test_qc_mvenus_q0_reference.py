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
    calls: list[tuple[str, bool]] = []
    values = q0.mlx_values(record, solve=False)

    def stub(code: str, n_ao: int) -> Any:
        def run(_: dict[str, Any], *, solve: bool) -> dict[str, Any]:
            calls.append((code, solve))
            return {**values, "n_ao": n_ao}

        return run

    monkeypatch.setattr(q0, "mlx_values", stub("mlx", 326))
    monkeypatch.setattr(q0, "run_pyscf", stub("pyscf", 325))
    with pytest.raises(ValueError, match="n_ao: expected 326"):
        q0.compare(record, solve=True)
    assert calls == [("mlx", False), ("pyscf", False)]


@pytest.fixture
def water_evidence(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Evidence for water with PySCF energies, as if the package had not changed since."""

    evidence = json.loads(WATER_EVIDENCE.read_text(encoding="utf-8"))
    package = evidence["mlx_atomistic"]["package_sha256"]
    monkeypatch.setattr(q0, "_package_sha256", lambda: package)
    return evidence


def test_comparison_reports_disagreement(
    water_evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    water, ours = water_evidence["structure"], water_evidence["mlx_atomistic"]
    energies = ours["occupied_energies"]
    monkeypatch.setattr(q0, "mlx_values", lambda _, solve: ours)

    def run(**changes: Any) -> dict[str, Any]:
        monkeypatch.setattr(q0, "run_pyscf", lambda _, solve: {**ours, **changes})
        return q0.compare(water, solve=True)

    assert run()["within_tolerance"]
    total = run(total_energy=ours["total_energy"] - 2e-8)
    assert not total["within_tolerance"]
    # The sign is this package minus PySCF.
    assert total["differences"]["total_energy"]["signed"] == pytest.approx(2e-8, rel=1e-5)
    orbital = run(occupied_energies=[*energies[:-1], energies[-1] + 2e-6])
    assert orbital["differences"]["occupied_energies"]["signed"] == pytest.approx(-2e-6)
    assert not orbital["within_tolerance"]
    for name, value in (
        ("spin", 2),
        ("charge", 1),
        ("geometry_sha256", "other atom order"),
        ("basis_sha256", "other contraction"),
        ("aux_basis_sha256", "other fitting basis"),
    ):
        with pytest.raises(ValueError, match=name):
            run(**{name: value})
    with pytest.raises(ValueError, match="nuclear repulsion differs"):
        run(nuclear_repulsion=ours["nuclear_repulsion"] + 1e-8)


BAD_VALUES = (
    ("occupied_energies", -0.5, "5 finite occupied"),
    ("occupied_energies", [-0.5], "5 finite occupied"),
    ("occupied_energies", [-0.5] * 4 + [float("nan")], "5 finite occupied"),
    ("occupied_energies", None, "5 finite occupied"),
    ("total_energy", float("inf"), "finite total energy"),
    ("total_energy", True, "finite total energy"),
    ("nuclear_repulsion", None, "finite nuclear repulsion"),
    ("converged", False, "did not converge"),
    ("converged", "false", "did not converge"),
)


@pytest.mark.parametrize("code", ("mlx_atomistic", "pyscf"))
@pytest.mark.parametrize(("name", "value", "message"), BAD_VALUES)
def test_incomplete_or_unconverged_values_are_refused(
    code: str,
    name: str,
    value: Any,
    message: str,
    water_evidence: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single orbital energy must not be compared with all orbitals of the other code."""

    water = water_evidence["structure"]
    changed = {**water_evidence, code: {**water_evidence[code], name: value}}
    real = q0.mlx_values

    def ours(record: dict[str, Any], *, solve: bool) -> dict[str, Any]:
        return changed["mlx_atomistic"] if solve else real(record, solve=False)

    monkeypatch.setattr(q0, "mlx_values", ours)
    monkeypatch.setattr(q0, "run_pyscf", lambda _, solve: changed["pyscf"])
    with pytest.raises(ValueError, match=message):
        q0.compare(water, solve=True)
    # NaN and infinity cannot be stored, so a file can only hold the other cases.
    try:
        sealed = q0.seal_record(changed)
    except ValueError:
        return
    with pytest.raises(ValueError, match=message):
        q0.verify_evidence(sealed, water)


def test_stored_pyscf_energies_check_this_package_without_pyscf(
    water_evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(q0, "run_pyscf", lambda *_, **__: pytest.fail("PySCF was called"))
    water = water_evidence["structure"]
    fresh = json.loads(json.dumps(q0.compare(water, solve=True, reuse=water_evidence)))
    assert fresh["within_tolerance"], fresh["differences"]
    assert fresh["pyscf"] == water_evidence["pyscf"]
    q0.verify_evidence(fresh, water)

    # Changed code, settings, tolerances or labels make only this package's energies stale.
    monkeypatch.setattr(q0, "_package_sha256", lambda: "changed code")
    with pytest.raises(ValueError, match="energies are stale.*--reuse"):
        q0.verify_evidence(fresh, water)
    rhf_settings = q0.SOLVER_SETTINGS["mlx_atomistic"]["rhf"]
    for settings, name in ((q0.TOLERANCES, "total_energy"), (rhf_settings, "energy_tol")):
        with monkeypatch.context() as patch:
            patch.setitem(settings, name, 2 * settings[name])
            with pytest.raises(ValueError, match="settings or tolerances changed"):
                q0.verify_evidence(fresh, water)
    relabeled = q0.seal_record({**water, "source": {"name": "water"}})
    again = q0.compare(relabeled, solve=True, reuse=fresh)
    q0.verify_evidence(again, relabeled)
    assert again["pyscf_reused_from"] == water_evidence["record_sha256"]


def test_mismatched_or_edited_evidence_is_refused(
    record: dict[str, Any], water_evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    water = water_evidence["structure"]
    q0.verify_evidence(water_evidence, water)
    with pytest.raises(ValueError, match="another structure"):
        q0.verify_evidence(water_evidence, record)
    with pytest.raises(ValueError, match="n_atoms: expected 31"):
        q0.compare(record, solve=True, reuse=water_evidence)
    moved = copy.deepcopy(water)
    moved["atoms"][1]["position_angstrom"][1] += 1e-9
    with pytest.raises(ValueError, match="geometry_sha256 differs"):
        q0.compare(q0.seal_record(moved), solve=True, reuse=water_evidence)

    edited = copy.deepcopy(water_evidence)
    edited["pyscf"]["total_energy"] += 1e-3
    for refuse in (q0.verify_evidence, lambda e, r: q0.compare(r, solve=True, reuse=e)):
        for changes, message in (
            ({"units": {}}, "edited"),
            ({"schema": "other"}, "no evidence file"),
            ({"solved": "false"}, "no energies"),
            ({"method": {**q0.METHOD, "basis": "sto-3g"}}, "PySCF energies are stale"),
        ):
            changed = {**water_evidence, **changes}
            if message != "edited":
                changed = q0.seal_record(changed)
            with pytest.raises(ValueError, match=message):
                refuse(changed, water)
        monkeypatch.setitem(q0.SOLVER_SETTINGS["pyscf"], "conv_tol", 1e-6)
        with pytest.raises(ValueError, match="PySCF energies are stale"):
            refuse(water_evidence, water)
        monkeypatch.setitem(q0.SOLVER_SETTINGS["pyscf"], "conv_tol", 1e-11)
    # A new checksum hides neither an energy nor a verdict that does not fit the others.
    for changed in (edited, {**water_evidence, "within_tolerance": False}):
        with pytest.raises(ValueError, match="do not follow"):
            q0.verify_evidence(q0.seal_record(changed), water)


def test_digests_follow_the_code_and_the_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlx_atomistic.qc

    for name in ("__init__.py", "rhf.py", "basis.gz", "notes.txt"):
        (tmp_path / name).write_text("old", encoding="utf-8")
    monkeypatch.setattr(mlx_atomistic.qc, "__file__", str(tmp_path / "__init__.py"))
    seen = [q0._package_sha256()]
    for name in ("rhf.py", "basis.gz", "notes.txt"):
        (tmp_path / name).write_text("new", encoding="utf-8")
        seen.append(q0._package_sha256())
    assert len(set(seen[:3])) == 3 and seen[3] == seen[2]

    shell = (0, 0, np.array([1.5, 0.5]), np.array([0.3, 0.7]))
    positions = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])

    def digests(atoms: list[str], xyz: np.ndarray, basis: list[Any]) -> tuple[str, str]:
        found = q0._setup_sha256(atoms, xyz, basis=basis)
        return found["geometry_sha256"], found["basis_sha256"]

    base = digests(["O", "H"], positions, [shell])
    assert digests(["O", "H"], positions * [-1.0, 1.0, 1.0], [shell]) == base
    assert digests(["H", "O"], positions, [shell])[0] != base[0]
    assert digests(["O", "H"], positions[::-1], [shell])[0] != base[0]
    for other in ((1, *shell[1:]), (0, 1, *shell[2:]), (*shell[:3], np.array([0.3, 0.70001]))):
        assert digests(["O", "H"], positions, [other])[1] != base[1]


def test_command_line_keeps_and_verifies_evidence(
    tmp_path: Path, water_evidence: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    source, output = str(WATER_EVIDENCE), tmp_path / "evidence.json"
    command = ["compare", "--structure", source, "--reuse", source]
    for arguments, message in (
        (["--output", str(output)], "--reuse needs --solve"),
        (["--solve", "--output", str(tmp_path / "missing" / "x.json")], "is not a directory"),
    ):
        with pytest.raises(SystemExit):
            q0.main([*command, *arguments])
        assert message in capsys.readouterr().err
    command += ["--solve", "--output", str(output)]
    assert q0.main(command) == 0
    assert q0.main(["verify", str(output), "--structure", source]) == 0
    assert "total_energy" in json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit):
        q0.main(command)
    assert "never overwritten" in capsys.readouterr().err

    # Refused evidence and a real disagreement have different exit codes.
    assert q0.main(["verify", str(output)]) == 2
    assert "water test geometry" in capsys.readouterr().err
    pyscf = {**water_evidence["pyscf"], "total_energy": -75.0}
    output.write_text(json.dumps(q0.seal_record({**water_evidence, "pyscf": pyscf})))
    other = ["compare", "--structure", source, "--solve", "--reuse", str(output)]
    assert q0.main(other) == 1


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
    live = q0.compare(water_evidence["structure"], solve=True)
    assert live["within_tolerance"], live["differences"]
    stored = water_evidence["pyscf"]
    assert live["pyscf"]["total_energy"] == pytest.approx(stored["total_energy"], abs=1e-10)
    np.testing.assert_allclose(
        live["pyscf"]["occupied_energies"], stored["occupied_energies"], rtol=0.0, atol=1e-8
    )
