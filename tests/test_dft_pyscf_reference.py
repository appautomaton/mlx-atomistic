"""Compare a periodic SCF with an independent FP64 plane-wave solution.

``scripts/generate_pyscf_silicon_reference.py`` wrote the reference values. It takes the
pseudopotential, PBE and the Ewald energy from PySCF and runs no code of this package. The
k-points form a time-reversal pair away from Gamma, so the runtime solves one of them and
counts it twice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    periodic_scf_forces,
    run_periodic_scf,
)
from mlx_atomistic.dft.kpoints import KPoint, KPointMesh

FIXTURE = Path(__file__).parent / "fixtures/dft/silicon-paired-kpoint-pyscf.json"
# FP32 orbitals give about 3e-7 hartree and 4e-7 hartree/bohr on macOS arm64.
ENERGY_LIMIT_HARTREE = 5.0e-6
TERM_LIMIT_HARTREE = 2.0e-5
FORCE_LIMIT_HARTREE_BOHR = 1.0e-5


@pytest.fixture(scope="module")
def reference():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def silicon(reference):
    pseudopotential = PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.GTH,
        valence_charge=4.0,
        gth_rloc=0.44,
        gth_coefficients=(-6.26928833,),
        gth_channels=(
            GTHProjectorChannel(
                0, 0.43563383, ((8.95174150, -2.70627082), (-2.70627082, 3.49378060))
            ),
            GTHProjectorChannel(1, 0.49794218, ((2.43127673,),)),
        ),
    )
    return PeriodicDFTSystem(
        Cell.triclinic(reference["cell_bohr"]),
        tuple(reference["grid"]),
        np.array(reference["positions_bohr"]),
        pseudopotential,
    )


def _solve(system, reference, start=None):
    mesh = KPointMesh(
        tuple(
            KPoint(tuple(kpoint), weight=weight, coordinate_system="reduced")
            for kpoint, weight in zip(
                reference["reduced_kpoints"], reference["weights"], strict=True
            )
        )
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=reference["cutoff_hartree"],
        kpoint_mesh=mesh,
        n_bands=4,
        config=PeriodicSCFConfig(
            max_iterations=60,
            density_tolerance=1.0e-6,
            # FP32 energies near 8 hartree cannot settle much below 1e-7.
            energy_tolerance=5.0e-7,
            orbital_tolerance=5.0e-6,
            davidson=PeriodicDavidsonConfig(
                max_iterations=60, tolerance=2.0e-6, max_subspace_size=32
            ),
        ),
        initial_density=None if start is None else start.density,
        initial_coefficients=None if start is None else start.continuation_coefficients,
    )
    assert result.converged
    return result


@pytest.fixture(scope="module")
def solution(silicon, reference):
    return _solve(silicon, reference)


@pytest.fixture(scope="module")
def forces(silicon, solution):
    return np.asarray(periodic_scf_forces(silicon, solution).forces, dtype=np.float64)


def test_reference_belongs_to_the_current_generator(reference):
    """Run the generator again after any change to it."""

    generator = Path(__file__).parents[1] / reference["generator"]
    assert hashlib.sha256(generator.read_bytes()).hexdigest() == reference["generator_sha256"]


def test_scf_energy_terms_and_eigenvalues_match_the_independent_solution(solution, reference):
    # One owner stands for both k-points of the pair.
    (owner,) = solution.owned_kpoints
    assert (owner.weight, owner.integration_weight) == (0.5, 1.0)
    expected = reference["energy_hartree"]
    assert solution.total_energy == pytest.approx(expected["total"], abs=ENERGY_LIMIT_HARTREE)
    for term in ("hartree", "xc", "ion_ewald"):
        assert solution.energy_by_term[term] == pytest.approx(
            expected[term], abs=TERM_LIMIT_HARTREE
        ), term
    for kpoint, eigenvalues in zip(
        solution.kpoints, reference["eigenvalues_hartree"], strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(kpoint.eigen.eigenvalues), eigenvalues, rtol=0.0, atol=TERM_LIMIT_HARTREE
        )


def test_forces_match_energy_differences_of_the_independent_solution(forces, reference):
    expected = np.array(reference["forces_hartree_per_bohr"])
    assert np.abs(expected).max() > 1000.0 * FORCE_LIMIT_HARTREE_BOHR
    np.testing.assert_allclose(forces, expected, rtol=0.0, atol=FORCE_LIMIT_HARTREE_BOHR)


def test_force_is_the_derivative_of_the_runtime_energy(silicon, solution, forces, reference):
    """Move one atom along its force and difference the energy of this runtime."""

    direction = np.zeros_like(forces)
    direction[0] = forces[0] / np.linalg.norm(forces[0])
    positions = np.array(reference["positions_bohr"])
    step = 0.03
    ends = [
        _solve(silicon.with_positions(positions + sign * step * direction), reference, solution)
        for sign in (1.0, -1.0)
    ]
    slope = (ends[0].total_energy - ends[1].total_energy) / (2.0 * step)
    assert -slope == pytest.approx(np.linalg.norm(forces[0]), abs=1.0e-4)
