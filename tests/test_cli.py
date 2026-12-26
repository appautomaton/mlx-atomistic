"""CPU tests for the user-facing mlx-atomistic CLI (prep, run, inspect)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlx_atomistic.io import read_dcd_frames
from mlx_atomistic.prep.cli import main


def _write_mini_tripeptide_pdb(path: Path) -> Path:
    """Write a minimal three-residue Ala-Glu-Gly peptide PDB with valid backbone geometry."""

    lines = [
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O",
        "ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00  0.00           C",
        "ATOM      6  N   GLU A   2       3.332   1.530   0.000  1.00  0.00           N",
        "ATOM      7  CA  GLU A   2       4.020   2.815   0.000  1.00  0.00           C",
        "ATOM      8  C   GLU A   2       5.534   2.640   0.000  1.00  0.00           C",
        "ATOM      9  O   GLU A   2       6.051   1.520   0.000  1.00  0.00           O",
        "ATOM     10  CB  GLU A   2       3.550   3.650   1.200  1.00  0.00           C",
        "ATOM     11  CG  GLU A   2       4.120   5.060   1.220  1.00  0.00           C",
        "ATOM     12  CD  GLU A   2       3.650   5.880   2.410  1.00  0.00           C",
        "ATOM     13  OE1 GLU A   2       2.480   5.740   2.820  1.00  0.00           O",
        "ATOM     14  OE2 GLU A   2       4.480   6.670   2.930  1.00  0.00           O",
        "ATOM     15  N   GLY A   3       6.250   3.760   0.000  1.00  0.00           N",
        "ATOM     16  CA  GLY A   3       7.705   3.740   0.000  1.00  0.00           C",
        "ATOM     17  C   GLY A   3       8.270   5.150   0.000  1.00  0.00           C",
        "ATOM     18  O   GLY A   3       7.510   6.120   0.000  1.00  0.00           O",
        "ATOM     19  OXT GLY A   3       9.510   5.260   0.000  1.00  0.00           O",
        "TER",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_cli_prep_inspect_and_staged_run_end_to_end(tmp_path: Path, capsys):
    pdb_path = _write_mini_tripeptide_pdb(tmp_path / "ala_glu_gly.pdb")
    prep_dir = tmp_path / "prepared"

    # 1. Inspect raw PDB
    rc = main(["--json", "inspect", str(pdb_path)])
    assert rc == 0
    raw_info = json.loads(capsys.readouterr().out)
    assert raw_info["kind"] == "biomolecule_structure"
    assert raw_info["chain_ids"] == ["A"]

    # 2. Prep with explicit protonation override GLU 2 -> GLH and small solvation box
    rc = main(
        [
            "--json",
            "prep",
            str(pdb_path),
            "--out",
            str(prep_dir),
            "--variant",
            "A:2=GLH",
            "--padding",
            "6.0",
            "--cutoff",
            "6.0",
            "--ionic-strength",
            "0.0",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    prep_info = json.loads(capsys.readouterr().out)
    assert prep_info["mode"] == "biomolecule"
    assert prep_info["atom_count"] > 50
    assert abs(prep_info["net_charge"]) < 1e-4
    assert (prep_dir / "prepared_system.json").exists()
    assert (prep_dir / "prepared_system.npz").exists()
    assert (prep_dir / "view.pdb").exists()

    # 3. Inspect prepared artifact
    rc = main(["--json", "inspect", str(prep_dir)])
    assert rc == 0
    art_info = json.loads(capsys.readouterr().out)
    assert art_info["kind"] == "prepared_system"
    assert art_info["production_ready"] is True
    assert art_info["blockers"] == []

    # 4. Run staged workflow on CPU (minimize -> heat -> equilibrate -> production)
    staged_dir = tmp_path / "staged"
    rc = main(
        [
            "--json",
            "run",
            str(prep_dir),
            "--out",
            str(staged_dir / "production.npz"),
            "--dcd-out",
            str(staged_dir / "production.dcd"),
            "--thermo-log-out",
            str(staged_dir / "thermo.csv"),
            "--topology-out",
            str(staged_dir / "view.pdb"),
            "--summary-out",
            str(staged_dir / "staged_run_summary.json"),
            "--device",
            "cpu",
            "--staged",
            "--minimize-steps",
            "2",
            "--heat-steps",
            "2",
            "--heat-stages",
            "2",
            "--equil-steps",
            "2",
            "--steps",
            "4",
            "--sample-interval",
            "2",
            "--diagnostic-interval",
            "2",
            "--dt",
            "0.001",
            "--checkpoint-out",
            str(staged_dir / "prod.ckpt.npz"),
        ]
    )
    assert rc == 0
    run_info = json.loads(capsys.readouterr().out)
    stage_names = [s["stage"] for s in run_info["stages"]]
    assert stage_names == ["minimize", "heat", "equilibrate", "production"]
    dcd_path = Path(run_info["dcd_out"])
    assert dcd_path.exists()
    dcd = read_dcd_frames(dcd_path)
    assert dcd.n_frames == 3
    assert dcd.n_atoms == prep_info["atom_count"]
    assert Path(run_info["thermo_log_out"]).exists()
    assert Path(run_info["npz_out"]).exists()
    assert Path(run_info["topology_out"]).exists()
    assert Path(run_info["summary_out"]).exists()

    # 5. Inspect DCD and checkpoint outputs
    rc = main(["--json", "inspect", str(dcd_path)])
    assert rc == 0
    dcd_info = json.loads(capsys.readouterr().out)
    assert dcd_info["kind"] == "dcd_trajectory"
    assert dcd_info["n_frames"] == 3

    rc = main(["--json", "inspect", str(staged_dir / "prod.ckpt.npz")])
    assert rc == 0
    ckpt_info = json.loads(capsys.readouterr().out)
    assert ckpt_info["kind"] == "simulation_checkpoint"
    assert ckpt_info["step"] == 4


def test_cli_prep_and_inspect_small_molecule_xyz(tmp_path: Path, capsys):
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0.0 0.0 0.0\nH 0.9572 0.0 0.0\nH -0.24 0.927 0.0\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "mol_out"
    rc = main(["--json", "prep", str(xyz), "--out", str(out_dir)])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["mode"] == "molecule"
    assert info["atom_count"] == 3
    assert (out_dir / "molecule.xyz").exists()
    assert (out_dir / "molecule.json").exists()

    rc = main(["--json", "inspect", str(xyz)])
    assert rc == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["kind"] == "molecule_structure"
    assert inspected["elements"] == ["H", "O"]


def test_cli_inspect_disulfide_and_missing_loop_and_sdf_charge(tmp_path: Path, capsys):
    # PDB with both a disulfide bridge (CYS 1 - CYS 5) and a missing loop break (res 1 -> res 5).
    pdb = tmp_path / "disulfide_loop.pdb"
    pdb.write_text(
        "\n".join(
            [
                "SSBOND   1 CYS A    1    CYS A    5",
                "ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00 20.00           N",
                "ATOM      2  CA  CYS A   1       1.458   0.000   0.000  1.00 20.00           C",
                "ATOM      3  C   CYS A   1       2.009   1.420   0.000  1.00 20.00           C",
                "ATOM      4  O   CYS A   1       1.251   2.390   0.000  1.00 20.00           O",
                "ATOM      5  CB  CYS A   1       1.986  -0.773  -1.209  1.00 20.00           C",
                "ATOM      6  SG  CYS A   1       3.780  -0.773  -1.209  1.00 20.00           S",
                "ATOM      7  N   CYS A   5       8.500   0.000   0.000  1.00 20.00           N",
                "ATOM      8  CA  CYS A   5       7.050   0.000   0.000  1.00 20.00           C",
                "ATOM      9  C   CYS A   5       6.500   1.420   0.000  1.00 20.00           C",
                "ATOM     10  O   CYS A   5       7.250   2.390   0.000  1.00 20.00           O",
                "ATOM     11  CB  CYS A   5       6.500  -0.773  -1.209  1.00 20.00           C",
                "ATOM     12  SG  CYS A   5       5.820  -0.773  -1.209  1.00 20.00           S",
                "TER",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc = main(["--json", "inspect", str(pdb)])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert len(info["disulfides"]) == 1
    assert len(info["missing_loops"]) == 1
    assert info["missing_loops"][0]["before_resid"] == 1
    assert info["missing_loops"][0]["after_resid"] == 5

    # Anionic SDF without --charge preserves parsed formal charge (-1).
    sdf = tmp_path / "hydroxide.sdf"
    sdf.write_text(
        "\n".join(
            [
                "hydroxide",
                "  mlx-atomistic",
                "",
                "  2  1  0  0  0  0  0  0  0  0999 V2000",
                "    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0",
                "    0.9600    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
                "  1  2  1  0  0  0  0",
                "M  CHG  1   1  -1",
                "M  END",
                "$$$$",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc = main(["--json", "prep", str(sdf), "--out", str(tmp_path / "oh_out")])
    assert rc == 0
    oh_info = json.loads(capsys.readouterr().out)
    assert oh_info["total_charge"] == -1

    # --charmm-str without explicit --ff fails closed instead of silently mixing AMBER 1-4 scales.
    str_file = tmp_path / "dummy.str"
    str_file.write_text("* empty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="default AMBER force field"):
        main(
            [
                "prep",
                str(pdb),
                "--out",
                str(tmp_path / "bad_mix"),
                "--charmm-str",
                str(str_file),
                "--charmm-residue",
                "LIG",
            ]
        )


def test_cli_staged_defaults_and_fail_closed_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace

    import mlx.core as mx
    import numpy as np

    import mlx_atomistic.prep.runner as runner_mod
    from mlx_atomistic.core import Cell
    from mlx_atomistic.prep.cli import (
        StagedProtocolConfig,
        build_parser,
        run_staged_protocol,
    )
    from mlx_atomistic.prep.runner import _production_neighbor_manager

    parser = build_parser()
    ns = parser.parse_args(["run", "prep_dir", "--staged"])
    assert ns.minimize_steps is None
    assert ns.equil_steps is None
    assert ns.restraint_k is None

    # Prepare a non-periodic vacuum artifact and verify NPT fails closed.
    pdb = _write_mini_tripeptide_pdb(tmp_path / "vac.pdb")
    vac_dir = tmp_path / "vac_prepared"
    main(["--json", "prep", str(pdb), "--out", str(vac_dir), "--no-solvate"])

    with pytest.raises(ValueError, match="periodic system"):
        run_staged_protocol(
            vac_dir,
            config=StagedProtocolConfig(ensemble="npt", minimize_steps=0, heat_steps=0),
        )

    with pytest.raises(ValueError, match="--resume-checkpoint is not supported with --staged"):
        main(
            [
                "run",
                str(vac_dir),
                "--staged",
                "--resume-checkpoint",
                str(tmp_path / "ckpt.npz"),
            ]
        )

    with pytest.raises(ValueError, match="diagnostic_interval must be positive"):
        main(
            [
                "run",
                str(vac_dir),
                "--staged",
                "--diagnostic-interval",
                "0",
            ]
        )

    # Triclinic cell falls back to periodic_cell_list (not orthorhombic mlx_cell_pairs).
    triclinic = Cell.triclinic([[30.0, 0.0, 0.0], [4.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
    tri_system = SimpleNamespace(cell=triclinic, positions=mx.zeros((10, 3), dtype=mx.float32))
    tri_terms = (
        SimpleNamespace(
            cutoff=9.0,
            electrostatics="pme",
            pme_config=SimpleNamespace(real_cutoff=9.0, assignment_order=4),
            topology=SimpleNamespace(n_atoms=10, nonbonded_pair_policy="lazy"),
        ),
    )
    nbr = _production_neighbor_manager(
        tri_system,
        tri_terms,
        require_production=True,
        fixed_cell=True,
    )
    assert nbr is not None
    assert nbr.backend == "periodic_cell_list"

    # Unbound pme_plan (None) does not admit mlx_interaction32 even on GPU.
    monkeypatch.setattr(runner_mod.mx, "default_device", lambda: "Device(gpu, 0)")
    ortho = Cell.cubic(60.0)
    unbound_pme_term = SimpleNamespace(
        cutoff=9.0,
        electrostatics="pme",
        pme_config=SimpleNamespace(real_cutoff=9.0, assignment_order=4),
        pme_plan=None,
        _aligned_lj_exclusion_pairs=np.empty((0, 2), dtype=np.int32),
        _aligned_lj_one_four_pairs=np.empty((0, 2), dtype=np.int32),
        topology=SimpleNamespace(n_atoms=3000, nonbonded_pair_policy="lazy"),
        nbfix_pairs=np.empty((0, 2), dtype=np.int32),
    )
    ortho_system = SimpleNamespace(cell=ortho, positions=mx.zeros((3000, 3), dtype=mx.float32))
    nbr_ortho = _production_neighbor_manager(
        ortho_system,
        (unbound_pme_term,),
        require_production=True,
        fixed_cell=True,
    )
    assert nbr_ortho is not None
    assert nbr_ortho.backend in {"mlx_cell_tiles", "mlx_cell_pairs"}
    assert nbr_ortho.backend != "mlx_interaction32"
