"""Restarts must not integrate a stored force that pulls across a full cell length."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic._session.carry import _session_boundary_identity
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import PositionalRestraintPotential
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, MonteCarloBarostat
from mlx_atomistic.prep.runner import _integration_boundary_sha256, run_mlx
from mlx_atomistic.simulation import Simulation
from tests.test_checkpoint_restart import _production_pme_checkpoint_fixture

SIDE = 12.0
STIFFNESS = 5.0
POSITIONS = np.array([[1.0, 5.0, 5.0], [6.0, 6.0, 6.0], [9.0, 2.0, 8.0]], dtype=np.float32)
VELOCITIES = np.array([[0.4, 0.1, 0.0], [0.0, -0.2, 0.3], [-0.1, 0.2, 0.1]], dtype=np.float32)
RESTRAINED = np.array([True, False, True])


def _reference(positions, shifted):
    reference = positions.copy()
    if shifted:
        # The first atom is held to the same lattice site through another image.
        reference[0, 0] -= SIDE
    return reference


def _with_direct_pull(checkpoint, reference, restrained):
    """Return the forces that a version without periodic restraints would have stored."""

    direct = checkpoint.positions - reference
    nearest = direct - SIDE * np.round(direct / SIDE)
    pull = -STIFFNESS * restrained[:, None] * (direct - nearest)
    return (checkpoint.forces + pull).astype(checkpoint.forces.dtype)


def _session(ensemble, *, periodic=True, shifted=True, restrained=True):
    terms = [LennardJonesPotential(sigma=2.0, epsilon=0.2, cutoff=4.0)]
    if restrained:
        terms.append(
            PositionalRestraintPotential(_reference(POSITIONS, shifted), RESTRAINED, k=STIFFNESS)
        )
    options = {
        "cell": Cell.cubic(SIDE) if periodic else None,
        "force_terms": terms,
        "thermostat": LangevinThermostat(temperature=0.3, friction=0.5, seed=9),
        "dt": 2e-3,
    }
    if ensemble == "npt":
        options["barostat"] = MonteCarloBarostat(
            temperature=0.3, pressure=0.01, interval=4, seed=3
        )
    if ensemble == "steered":
        steering = {
            "ligand_indices": [1],
            "direction": [1.0, 0.0, 0.0],
            "target_start": 6.0,
            "target_velocity": 0.5,
            "bias_k": 2.0,
        }
        return terms, Simulation.steered(POSITIONS, VELOCITIES, **steering, **options)
    return terms, Simulation(POSITIONS, VELOCITIES, **options)


@pytest.mark.parametrize("ensemble", ["nvt", "npt", "steered"])
def test_session_replaces_a_stored_pull_across_the_cell(ensemble):
    _, continuous = _session(ensemble)
    continuous.run(20)
    terms, first = _session(ensemble)
    first.run(10)
    checkpoint = first.checkpoint()
    outdated = replace(
        checkpoint,
        forces=_with_direct_pull(checkpoint, _reference(POSITIONS, True), RESTRAINED),
        metadata=dict(checkpoint.metadata),
    )
    assert np.abs(outdated.forces - checkpoint.forces).max() == pytest.approx(60.0, rel=1e-5)
    outdated.metadata["session_boundary_sha256"] = _session_boundary_identity(outdated)

    for saved in (checkpoint, outdated):
        resumed = Simulation.from_checkpoint(saved, force_terms=terms)
        assert resumed._carry.boundary_valid is False
        resumed.run(10)
        for name in ("positions", "velocities", "forces"):
            np.testing.assert_allclose(
                getattr(resumed.state, name), getattr(continuous.state, name), atol=2e-6
            )


@pytest.mark.parametrize(
    "case",
    [{"shifted": False}, {"restrained": False}, {"periodic": False}],
    ids=["same image", "no restraint", "no cell"],
)
@pytest.mark.parametrize("ensemble", ["nvt", "npt", "steered"])
def test_session_reuses_every_other_stored_force(ensemble, case):
    if ensemble == "npt" and "periodic" in case:
        pytest.skip("NPT needs a cell")
    _, continuous = _session(ensemble, **case)
    continuous.run(20)
    terms, first = _session(ensemble, **case)
    first.run(10)
    checkpoint = first.checkpoint()
    resumed = Simulation.from_checkpoint(checkpoint, force_terms=terms)
    assert resumed._carry.boundary_valid is True
    np.testing.assert_array_equal(resumed.state.forces, checkpoint.forces)
    resumed.run(10)
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            getattr(resumed.state, name), getattr(continuous.state, name)
        )


@pytest.mark.parametrize("shifted", [True, False], ids=["another image", "same image"])
@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_prepared_restart_replaces_a_stored_pull_across_the_cell(monkeypatch, ensemble, shifted):
    import mlx_atomistic.md as md_module

    prepared = _production_pme_checkpoint_fixture()
    # Away from the faces, so that wrapping does not change the image of an atom.
    positions = np.asarray(prepared.positions) + np.float32(3.0)
    restrained = np.array([True, False, False])
    reference = _reference(positions, shifted)
    prepared = replace(
        prepared,
        positions=positions,
        restraint_mask=restrained,
        reference_positions=reference,
        molecule_ids=np.array([0, 0, 1], dtype=np.int32),
    )
    options = {
        "temperature": 1.0,
        "friction": 0.1,
        "seed": 29,
        "restraint_k": STIFFNESS,
        "minimize_steps": 0,
        "equilibration_steps": 0,
        "require_production": True,
        # Integration forces then come from the neighbor list and not from diagnostics.
        "eager_nonbonded_pair_limit": 0,
    }
    if ensemble == "npt":
        options |= {
            "barostat_interval": 2,
            "protocol_overrides": {
                "ensemble": "NPT",
                "proof_mode": "short_npt",
                "barostat": "monte_carlo",
                "npt_barostat": True,
            },
        }

    def advance(steps, checkpoint=None):
        outputs = {}
        result = run_mlx(
            prepared,
            steps=steps,
            resume_checkpoint=checkpoint,
            _capture_outputs=outputs,
            **options,
        )
        return result.final_state, outputs["checkpoint"]

    expected, _ = advance(5)
    _, checkpoint = advance(3)
    if shifted:
        forces = _with_direct_pull(checkpoint, reference, restrained)
        assert np.abs(forces - checkpoint.forces).max() == pytest.approx(60.0, rel=1e-5)
        checkpoint = replace(checkpoint, forces=forces, metadata=dict(checkpoint.metadata))
        key = f"{ensemble}_boundary_sha256"
        checkpoint.metadata[key] = _integration_boundary_sha256(
            checkpoint,
            ensemble=ensemble,
            force_identity=checkpoint.metadata["force_identity_sha256"],
            cell=checkpoint.cell,
            neighbor_reference_positions=checkpoint.neighbor_reference_positions,
            neighbor_policy=checkpoint.neighbor_policy,
            neighbor_state=checkpoint.neighbor_state,
        )
    # Diagnostics at the boundary are evaluated again and must not reach a reused force.
    make_evaluator = md_module._make_energy_forces_by_term_evaluator
    offsets = []

    def make_probe(*args, **kwargs):
        evaluate = make_evaluator(*args, **kwargs)

        def probe(positions):
            energy, forces, terms, virial = evaluate(positions)
            offsets.append(0.0 if shifted else 10.0)
            return energy, forces + offsets[-1], terms, virial

        return probe

    monkeypatch.setattr(md_module, "_make_energy_forces_by_term_evaluator", make_probe)
    actual, _ = advance(2, checkpoint)
    assert offsets
    # Constraint projection at the end of a segment rounds differently in the last bit.
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), atol=2e-5 if shifted else 1e-6
        )
