"""Opt-in OpenMM 8.7 FP64 Reference parity tests for the native XML builder.

These tests stay skipped during normal CPU pytest runs and execute only when
invoked through ``python3 scripts/run_ref.py -m pytest --run-reference``.
"""

from __future__ import annotations

import pathlib

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.builder import XMLForceField, load_structure, prepare_pdb
from mlx_atomistic.prep.io import save_prepared_system

pytestmark = pytest.mark.reference

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_MV_CANDIDATES = (
    _REPO_ROOT / "results" / "mvenus" / "inputs",
    _REPO_ROOT.parents[2] / "results" / "mvenus" / "inputs"
    if len(_REPO_ROOT.parents) >= 3
    else _REPO_ROOT / "results" / "mvenus" / "inputs",
)
_MV_INPUTS = next((p for p in _MV_CANDIDATES if p.is_dir()), _MV_CANDIDATES[0])

_CR2_BONDS: tuple[tuple[str, str], ...] = (
    ("N", "H"), ("N", "CA1"), ("CA1", "HA11"), ("CA1", "HA12"), ("CA1", "C1"),
    ("C1", "N3"), ("C1", "N2"), ("N2", "CA2"), ("CA2", "C2"), ("CA2", "CB2"),
    ("C2", "N3"), ("C2", "O2"), ("N3", "CA3"), ("CA3", "HA31"), ("CA3", "HA32"),
    ("CA3", "C"), ("C", "O"), ("CB2", "HB2"), ("CB2", "CG2"), ("CG2", "CD1"),
    ("CG2", "CD2"), ("CD1", "HD1"), ("CD1", "CE1"), ("CD2", "HD2"), ("CD2", "CE2"),
    ("CE1", "HE1"), ("CE1", "CZ"), ("CE2", "HE2"), ("CE2", "CZ"), ("CZ", "OH"),
)


def _import_openmm():
    openmm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    unit = pytest.importorskip("openmm.unit")
    return openmm, app, unit


def _evaluate_mlx_terms(prepared, tmp_path: pathlib.Path, *, cutoff: float | None):
    out_dir = tmp_path / "mlx_prepared"
    save_prepared_system(prepared, out_dir)
    artifact = load_prepared_mlx_artifact(out_dir, require_production=False)
    system, force_terms, _ = build_mlx_system_from_artifact(
        artifact,
        restraint_k=0.0,
        eager_nonbonded_pair_limit=50_000,
    )
    cell = system.cell
    pairs = None
    if cell is not None and cutoff is not None:
        mgr = NeighborListManager(cell, cutoff=float(cutoff), skin=1.5, backend="mlx_cell_pairs")
        nlist = mgr.update(system.positions)
        pairs = nlist.pairs
    bound_terms = []
    for term in force_terms:
        if getattr(term, "electrostatics", None) == "pme" and cell is not None:
            term = term.bind_pme_plan(cell)
        bound_terms.append(term)

    per_term: dict[str, float] = {}
    total_energy = 0.0
    total_forces = np.zeros((prepared.atom_count, 3), dtype=np.float64)
    for term in bound_terms:
        if getattr(term, "name", "") == "nonbonded" and pairs is not None:
            e_val, f_val = term.energy_forces(system.positions, cell, pairs=pairs)
        else:
            e_val, f_val = term.energy_forces(system.positions, cell)
        mx.eval(e_val, f_val)
        ev = float(e_val.item())
        per_term[term.name] = per_term.get(term.name, 0.0) + ev
        total_energy += ev
        total_forces += np.asarray(f_val, dtype=np.float64)
    return per_term, total_energy, total_forces


def _write_prepared_as_pdb(prepared, dest: pathlib.Path) -> None:
    lines: list[str] = []
    if prepared.cell_lengths.size == 3:
        lx, ly, lz = (float(x) for x in prepared.cell_lengths)
        lines.append(
            f"CRYST1{lx:9.3f}{ly:9.3f}{lz:9.3f}  90.00  90.00  90.00 P 1           1"
        )
    prev_chain = None
    for idx in range(prepared.atom_count):
        chain_id = str(prepared.chain_ids[idx])[:1] or "A"
        if prev_chain is not None and chain_id != prev_chain:
            lines.append("TER")
        prev_chain = chain_id
        aname = str(prepared.atom_names[idx])
        aname_fmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
        rname = str(prepared.residue_names[idx])[:3]
        rid = int(prepared.residue_ids[idx])
        x, y, z = (float(c) for c in prepared.positions[idx])
        elem = str(prepared.symbols[idx]).strip().upper()[:2]
        serial = (idx + 1) % 100000
        lines.append(
            f"ATOM  {serial:5d} {aname_fmt} {rname:>3s} {chain_id:1s}{rid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
        )
    lines.append("TER")
    lines.append("END")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_amber_ff14sb_tip3p_solvated_pme_matches_openmm_reference(tmp_path: pathlib.Path):
    """Verify native ff14SB + TIP3P solvated PME build against OpenMM 8.7 Reference."""

    openmm, app, unit = _import_openmm()

    # Build a 3-residue ALA-GLU-GLY peptide with internal protonated GLH natively.
    pdb_text = "\n".join(
        [
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB  ALA A   1       1.986  -0.773  -1.209  1.00 20.00           C",
            "ATOM      6  N   GLU A   2       3.326   1.545   0.000  1.00 20.00           N",
            "ATOM      7  CA  GLU A   2       4.000   2.838   0.000  1.00 20.00           C",
            "ATOM      8  C   GLU A   2       5.510   2.670   0.000  1.00 20.00           C",
            "ATOM      9  O   GLU A   2       6.030   1.550   0.000  1.00 20.00           O",
            "ATOM     10  CB  GLU A   2       3.550   3.680   1.190  1.00 20.00           C",
            "ATOM     11  CG  GLU A   2       4.180   5.070   1.220  1.00 20.00           C",
            "ATOM     12  CD  GLU A   2       3.720   5.880   2.420  1.00 20.00           C",
            "ATOM     13  OE1 GLU A   2       2.540   6.270   2.480  1.00 20.00           O",
            "ATOM     14  OE2 GLU A   2       4.560   6.120   3.310  1.00 20.00           O",
            "ATOM     15  N   GLY A   3       6.210   3.800   0.000  1.00 20.00           N",
            "ATOM     16  CA  GLY A   3       7.665   3.830   0.000  1.00 20.00           C",
            "ATOM     17  C   GLY A   3       8.215   5.250   0.000  1.00 20.00           C",
            "ATOM     18  O   GLY A   3       7.460   6.220   0.000  1.00 20.00           O",
            "TER",
            "END",
        ]
    )
    raw_pdb = tmp_path / "ala_glu_gly.pdb"
    raw_pdb.write_text(pdb_text + "\n", encoding="utf-8")

    native_prep = prepare_pdb(
        raw_pdb,
        residue_variants={("A", 2): "GLH"},
        solvate=True,
        padding=8.0,
        ionic_strength_m=0.15,
        nonbonded_cutoff=8.0,
        seed=11,
    )

    # Export exact PDB-rounded coordinates so both engines read identical geometry.
    roundtrip_pdb = tmp_path / "solvated_roundtrip.pdb"
    _write_prepared_as_pdb(native_prep, roundtrip_pdb)

    # Re-parameterize the exact PDB coordinates through our native XMLForceField.
    native_ff = XMLForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    struct = load_structure(roundtrip_pdb)
    struct.infer_bonds()
    prepared = native_ff.create_prepared_system(
        struct,
        constraints="hbonds",
        rigid_water=True,
        flexible_constraints=True,
        nonbonded_cutoff=8.0,
        pme_order=5,
    )

    # Independently parameterize the exact same PDB with OpenMM 8.7 Reference.
    omm_pdb = app.PDBFile(str(roundtrip_pdb))
    omm_ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    omm_sys = omm_ff.createSystem(
        omm_pdb.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.8 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        flexibleConstraints=True,
    )
    nb_force = next(f for f in omm_sys.getForces() if isinstance(f, openmm.NonbondedForce))
    mesh = tuple(int(x) for x in prepared.pme_mesh_shape)
    alpha_nm = float(prepared.pme_alpha[0]) * 10.0
    nb_force.setPMEParameters(alpha_nm, mesh[0], mesh[1], mesh[2])
    nb_force.setUseDispersionCorrection(
        bool(prepared.metadata.protocol_metadata["nonbonded"]["dispersion_correction"])
    )

    for idx, force in enumerate(omm_sys.getForces()):
        force.setForceGroup(idx)

    integrator = openmm.VerletIntegrator(0.002 * unit.picoseconds)
    ctx = openmm.Context(omm_sys, integrator, openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(omm_pdb.positions)
    box_vecs = omm_pdb.topology.getPeriodicBoxVectors()
    ctx.setPeriodicBoxVectors(*box_vecs)

    st = ctx.getState(getEnergy=True, getForces=True)
    omm_total_e = float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    omm_forces = np.asarray(
        st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom),
        dtype=np.float64,
    )
    omm_by_type: dict[str, float] = {}
    for idx, force in enumerate(omm_sys.getForces()):
        if isinstance(force, openmm.CMMotionRemover):
            continue
        ge = float(
            ctx.getState(getEnergy=True, groups={idx})
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
        )
        omm_by_type[type(force).__name__] = omm_by_type.get(type(force).__name__, 0.0) + ge

    mlx_by_term, mlx_total_e, mlx_forces = _evaluate_mlx_terms(
        prepared,
        tmp_path,
        cutoff=8.0,
    )

    # Bonded terms agree within FP32 precision.
    assert mlx_by_term["bond"] == pytest.approx(
        omm_by_type["HarmonicBondForce"], rel=1e-4, abs=1e-2
    )
    assert mlx_by_term["angle"] == pytest.approx(
        omm_by_type["HarmonicAngleForce"], rel=1e-4, abs=1e-2
    )
    mlx_torsion = mlx_by_term.get("dihedral", 0.0) + mlx_by_term.get("improper", 0.0)
    assert mlx_torsion == pytest.approx(
        omm_by_type["PeriodicTorsionForce"], rel=1e-4, abs=1e-2
    )
    # Nonbonded PME + LJ + dispersion + 1-4 exceptions match tightly.
    assert mlx_by_term["nonbonded"] == pytest.approx(
        omm_by_type["NonbondedForce"], rel=5e-4, abs=1.0
    )
    assert mlx_total_e == pytest.approx(omm_total_e, rel=5e-4, abs=1.0)
    rms_f = float(np.sqrt(np.mean((mlx_forces - omm_forces) ** 2)))
    ref_rms_f = float(np.sqrt(np.mean(omm_forces**2)))
    assert rms_f / max(1.0, ref_rms_f) < 5e-4


def test_mvenus_7pnn_charmm36_2024_matches_openmm_reference(tmp_path: pathlib.Path):
    """Verify full 3,619-atom 7PNN mVenus (CR2 + Glu221 GLH) against OpenMM 8.7 Reference."""

    openmm, app, unit = _import_openmm()

    c36_path = pathlib.Path(app.__file__).parent / "data" / "charmm36_2024.xml"
    cr2_xml = _MV_INPUTS / "cr2_anionic.xml"
    clean_pdb = _MV_INPUTS / "7PNN_clean_anionic.pdb"
    if not (c36_path.is_file() and cr2_xml.is_file() and clean_pdb.is_file()):
        pytest.skip("mVenus 7PNN local fixtures or charmm36_2024.xml not available")

    def _add_cr2_bonds(topology):
        res_by_id = {r.id: r for r in topology.residues() if r.chain.id == "A"}
        cr2_map = {a.name: a for a in res_by_id["66"].atoms()}
        existing = {(min(a.index, b.index), max(a.index, b.index)) for a, b in topology.bonds()}
        for a1, a2 in _CR2_BONDS:
            if a1 in cr2_map and a2 in cr2_map:
                ua, va = cr2_map[a1], cr2_map[a2]
                pair = (min(ua.index, va.index), max(ua.index, va.index))
                if pair not in existing:
                    topology.addBond(ua, va)
                    existing.add(pair)
        for ua, va in (
            (next(a for a in res_by_id["65"].atoms() if a.name == "C"), cr2_map["N"]),
            (cr2_map["C"], next(a for a in res_by_id["67"].atoms() if a.name == "N")),
        ):
            pair = (min(ua.index, va.index), max(ua.index, va.index))
            if pair not in existing:
                topology.addBond(ua, va)
                existing.add(pair)

    omm_pdb = app.PDBFile(str(clean_pdb))
    omm_ff = app.ForceField(str(c36_path), str(cr2_xml))
    modeller = app.Modeller(omm_pdb.topology, omm_pdb.positions)
    modeller.deleteWater()
    _add_cr2_bonds(modeller.topology)
    variants = [
        "GLH" if (res.name == "GLU" and res.id == "221") else None
        for res in modeller.topology.residues()
    ]
    modeller.addHydrogens(omm_ff, pH=7.4, variants=variants)

    # Place protein inside a generous 96 A cubic cell so periodic PME exercises NBFIX + 1-4 + PME.
    box_l_ang = 96.0
    box_l_nm = box_l_ang / 10.0
    modeller.topology.setPeriodicBoxVectors(
        (
            openmm.Vec3(box_l_nm, 0.0, 0.0) * unit.nanometer,
            openmm.Vec3(0.0, box_l_nm, 0.0) * unit.nanometer,
            openmm.Vec3(0.0, 0.0, box_l_nm) * unit.nanometer,
        )
    )
    all_atom_pdb = tmp_path / "mvenus_prot_box.pdb"
    with all_atom_pdb.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)

    # Native zero-OpenMM XMLForceField parameterization on the exact same PDB!
    native_ff = XMLForceField(c36_path, cr2_xml)
    struct = load_structure(all_atom_pdb)
    struct.box_lengths = (box_l_ang, box_l_ang, box_l_ang)
    struct.box_matrix = np.diag([box_l_ang, box_l_ang, box_l_ang])
    struct.infer_bonds()
    prepared = native_ff.create_prepared_system(
        struct,
        constraints="hbonds",
        rigid_water=False,
        flexible_constraints=True,
        nonbonded_cutoff=10.0,
        pme_order=5,
        background_policy="uniform_neutralizing_plasma",
        use_dispersion_correction=False,
    )

    counts = prepared.metadata.compatibility_report["term_counts"]
    assert prepared.atom_count == 3619
    assert counts["harmonic_angle"] == 6623
    assert counts["periodic_dihedral"] == 9420
    assert counts["charmm_harmonic_improper"] == 646
    assert counts["charmm_cmap"] == 226
    assert counts["distance_constraint"] == 1789
    assert counts["nbfix_pair_overrides"] > 0
    assert float(np.sum(prepared.charges, dtype=np.float64)) == pytest.approx(-6.0, abs=1e-4)

    # Independent OpenMM 8.7 Reference evaluation with matched PME mesh/alpha and no LRC.
    omm_pdb2 = app.PDBFile(str(all_atom_pdb))
    _add_cr2_bonds(omm_pdb2.topology)
    omm_sys = omm_ff.createSystem(
        omm_pdb2.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        flexibleConstraints=True,
        useDispersionCorrection=False,
    )
    nb_force = next(f for f in omm_sys.getForces() if isinstance(f, openmm.NonbondedForce))
    mesh = tuple(int(x) for x in prepared.pme_mesh_shape)
    alpha_nm = float(prepared.pme_alpha[0]) * 10.0
    nb_force.setPMEParameters(alpha_nm, mesh[0], mesh[1], mesh[2])
    nb_force.setUseDispersionCorrection(False)
    for force in omm_sys.getForces():
        if isinstance(force, openmm.CustomNonbondedForce):
            force.setUseLongRangeCorrection(False)
    for idx, force in enumerate(omm_sys.getForces()):
        force.setForceGroup(idx)

    integrator = openmm.VerletIntegrator(0.002 * unit.picoseconds)
    ctx = openmm.Context(omm_sys, integrator, openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(omm_pdb2.positions)
    ctx.setPeriodicBoxVectors(*omm_pdb2.topology.getPeriodicBoxVectors())
    st = ctx.getState(getEnergy=True, getForces=True)
    omm_total_e = float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    omm_forces = np.asarray(
        st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom),
        dtype=np.float64,
    )
    omm_by_type: dict[str, float] = {}
    for idx, force in enumerate(omm_sys.getForces()):
        if isinstance(force, openmm.CMMotionRemover):
            continue
        ge = float(
            ctx.getState(getEnergy=True, groups={idx})
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
        )
        omm_by_type[type(force).__name__] = omm_by_type.get(type(force).__name__, 0.0) + ge

    mlx_by_term, mlx_total_e, mlx_forces = _evaluate_mlx_terms(
        prepared,
        tmp_path,
        cutoff=10.0,
    )

    # OpenMM merges AmoebaUreyBradleyForce into HarmonicBondForce.
    mlx_bond_plus_ub = mlx_by_term["bond"] + mlx_by_term["urey_bradley"]
    assert mlx_bond_plus_ub == pytest.approx(
        omm_by_type["HarmonicBondForce"], rel=1e-4, abs=0.05
    )
    assert mlx_by_term["angle"] == pytest.approx(
        omm_by_type["HarmonicAngleForce"], rel=1e-4, abs=0.05
    )
    assert mlx_by_term["dihedral"] == pytest.approx(
        omm_by_type["PeriodicTorsionForce"], rel=1e-4, abs=0.05
    )
    assert mlx_by_term["charmm_cmap_terms"] == pytest.approx(
        omm_by_type["CMAPTorsionForce"], rel=1e-4, abs=0.05
    )
    # 646 CHARMM36-2024 <Script> harmonic impropers (small <0.5 kJ/mol diff from
    # symmetric carboxylate/guanidinium OE1/OE2 label preservation vs OpenMM).
    assert mlx_by_term["improper"] == pytest.approx(
        omm_by_type["CustomTorsionForce"], abs=1.0
    )
    # OpenMM splits PME Coulomb + LJ-NBFIX + 1-4 LJ across NonbondedForce,
    # CustomNonbondedForce, and CustomBondForce.
    omm_nonbonded_total = (
        omm_by_type["NonbondedForce"]
        + omm_by_type["CustomNonbondedForce"]
        + omm_by_type["CustomBondForce"]
    )
    assert mlx_by_term["nonbonded"] == pytest.approx(omm_nonbonded_total, rel=5e-4, abs=2.0)
    assert mlx_total_e == pytest.approx(omm_total_e, rel=5e-4, abs=2.5)
    # Check per-atom force parity across all 3,619 atoms.
    rms_f = float(np.sqrt(np.mean((mlx_forces - omm_forces) ** 2)))
    ref_rms_f = float(np.sqrt(np.mean(omm_forces**2)))
    assert rms_f / max(1.0, ref_rms_f) < 5e-3
