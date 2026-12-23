"""Compare imported force fields with frozen OpenMM Reference energies and forces.

``scripts/generate_openmm_golden_reference.py`` wrote the reference values in double
precision and runs no code of this package. Each system goes through its native importer,
a saved and reloaded artifact, and the runtime force terms.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.prep import import_charmm_psf, import_gromacs_top_gro
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.topology_import import import_amber_prmtop

ROOT = Path(__file__).parents[1]
REFERENCE = json.loads(
    (ROOT / "tests/fixtures/openmm/golden-reference.json").read_text(encoding="utf-8")
)
SYSTEMS = REFERENCE["systems"]
# Limits are absolute, in kJ/mol and kJ/mol/angstrom. FP32 coordinates times stiff force
# constants set the bond and angle errors. The largest errors on macOS arm64 are 7.4e-5 for
# bond energy, 1.3e-4 for GBSA energy and 3.1e-5 for every other energy. For forces they are
# 2.1e-3 for bonds, 7.9e-4 for angles and 5.0e-5 for every other term.
ENERGY_LIMITS = {"bond": 1.0e-3, "gbsa": 1.0e-3}
ENERGY_LIMIT = 2.0e-4
FORCE_LIMITS = {"bond": 1.0e-2, "angle": 4.0e-3}
FORCE_LIMIT = 3.0e-4


def _import(name):
    paths = {role: ROOT / entry["path"] for role, entry in SYSTEMS[name]["inputs"].items()}
    if name == "charmm":
        prepared = import_charmm_psf(
            psf_path=paths["psf"],
            params=paths["prm"],
            coords_path=paths["coordinates"],
        )
        nonbonded = {
            "cutoff": SYSTEMS[name]["cutoff_angstrom"],
            "switch_distance": SYSTEMS[name]["switch_distance_angstrom"],
        }
        metadata = replace(prepared.metadata, protocol_metadata={"nonbonded": nonbonded})
        return replace(prepared, metadata=metadata)
    if name == "gromacs":
        return import_gromacs_top_gro(top_path=paths["top"], gro_path=paths["coordinates"])
    return import_amber_prmtop(
        prmtop_path=paths["prmtop"], coords_path=paths["coordinates"], implicit_solvent="obc2"
    )


def _evaluate(name, directory):
    """Return the energies and forces of the runtime terms, keyed like the reference."""

    save_prepared_system(_import(name), directory)
    artifact = load_prepared_mlx_artifact(directory, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)
    positions = mx.array(np.asarray(artifact.arrays["positions"], dtype=np.float32))
    energies, forces = {}, {}
    for term in terms:
        if term.name == "nonbonded":
            _, term_forces, components = term.energy_forces_with_components(
                positions, system.cell
            )
        else:
            energy, term_forces = term.energy_forces(positions, system.cell)
            components = {term.name: energy}
        for key, energy in components.items():
            energies[key] = float(energy)
        # The energy-only path has its own code in most terms.
        assert float(term.potential_energy(positions, system.cell)) == pytest.approx(
            sum(float(energy) for energy in components.values()), abs=ENERGY_LIMIT, rel=0.0
        ), term.name
        forces[term.name] = np.asarray(term_forces, dtype=np.float64)
    if name == "amber":
        # OpenMM keeps AMBER proper and improper torsions in one force.
        energies["dihedral"] += energies.pop("improper")
        forces["dihedral"] += forces.pop("improper")
    return energies, forces


@pytest.mark.parametrize(
    ("path", "digest"),
    [
        (REFERENCE["generator"], REFERENCE["generator_sha256"]),
        *(
            (entry["path"], entry["sha256"])
            for system in SYSTEMS.values()
            for entry in system["inputs"].values()
        ),
    ],
)
def test_reference_belongs_to_the_current_generator_and_inputs(path, digest):
    """Run the generator again after any change to it or to an input file."""

    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("name", SYSTEMS)
def test_runtime_terms_match_openmm_reference(name, tmp_path):
    expected = SYSTEMS[name]
    energies, forces = _evaluate(name, tmp_path)
    assert energies.keys() == expected["energy"].keys()
    assert forces.keys() == expected["forces"].keys()
    for term, energy in expected["energy"].items():
        limit = ENERGY_LIMITS.get(term, ENERGY_LIMIT)
        assert energies[term] == pytest.approx(energy, abs=limit, rel=0.0), term
    for term, values in expected["forces"].items():
        limit = FORCE_LIMITS.get(term, FORCE_LIMIT)
        np.testing.assert_allclose(forces[term], values, rtol=0.0, atol=limit, err_msg=term)
