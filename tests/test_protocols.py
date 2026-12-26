import numpy as np
import pytest

from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LennardJonesPotential
from mlx_atomistic.protocols import (
    MinimizeThenNVTProtocol,
    ProtocolCompatibilityError,
    protocol_readiness_report,
    run_minimize_then_nvt,
    validate_gpcrmd_protocol_request,
    validate_md_protocol_request,
)


class _ExplodingPotential:
    name = "exploding"

    def energy_forces(self, positions, cell=None, pairs=None):
        raise AssertionError("protocol gate allowed integration to start")


def _small_periodic_fixture():
    positions = np.array(
        [[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [1.0, 2.2, 1.0], [2.2, 2.2, 1.0]],
        dtype=np.float32,
    )
    velocities = np.array(
        [[0.02, 0.0, 0.0], [-0.01, 0.01, 0.0], [0.0, -0.02, 0.0], [0.0, 0.01, 0.01]],
        dtype=np.float32,
    )
    masses = np.ones((4,), dtype=np.float32)
    return positions, velocities, masses, Cell.cubic(6.0), LennardJonesPotential(cutoff=2.5)


def test_gpcrmd_protocol_gate_accepts_short_nvt_metadata():
    report = validate_gpcrmd_protocol_request({"ensemble": "NVT"})

    assert report.accepted is True
    assert report.blockers == ()
    assert report.metadata["ensemble"] == "NVT"
    assert report.metadata["proof_mode"] == "short_nvt"
    assert report.metadata["barostat"] == "none"
    assert report.metadata["barostat_status"] == "not_required_for_nvt_proof"
    assert report.metadata["npt_barostat"] is False
    assert report.metadata["membrane_barostat"] is False
    assert report.metadata["required_entry_point"] == "simulate_nvt"


@pytest.mark.parametrize(
    "metadata",
    [
        {"ensemble": "NVT"},
        {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "anisotropic",
            "npt_barostat": True,
        },
        {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "membrane_barostat": "xy",
        },
    ],
)
def test_gpcrmd_compatibility_name_matches_shared_md_gate(metadata):
    shared = validate_md_protocol_request(metadata)
    compatibility = validate_gpcrmd_protocol_request(metadata)

    assert compatibility == shared
    assert shared.metadata["required_entry_point"] == (
        "simulate_npt" if shared.ensemble == "NPT" else "simulate_nvt"
    )


def test_shared_protocol_gate_normalizes_semiisotropic_as_membrane_geometry():
    report = validate_md_protocol_request(
        {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "semiisotropic",
        }
    )

    assert report.accepted is True
    assert report.metadata["barostat_mode"] == "membrane"
    assert report.metadata["required_entry_point"] == "simulate_npt"


@pytest.mark.parametrize(
    ("metadata", "blocker"),
    [
        ({"ensemble": "not-npt", "barostat": "monte_carlo"}, "unsupported_ensemble"),
        (
            {"ensemble": "NVT", "barostat": "monte_carlo", "npt_barostat": True},
            "ensemble_barostat_mismatch",
        ),
    ],
)
def test_shared_protocol_gate_rejects_ambiguous_ensemble_requests(metadata, blocker):
    report = validate_md_protocol_request(metadata)

    assert report.accepted is False
    assert blocker in report.blockers


def test_protocol_readiness_report_uses_shared_schema():
    report = protocol_readiness_report({"ensemble": "NPT", "barostat": "monte_carlo"})
    payload = report.to_dict()

    assert payload["name"] == "protocol"
    assert payload["status"] == "proof-level"
    assert payload["blockers"] == []
    assert payload["metadata"]["proof_mode"] == "short_npt"

    blocked = protocol_readiness_report({"ensemble": "NPT", "proof_mode": "short_nvt"})
    assert blocked.status == "blocked"
    assert blocked.blockers == ("barostat", "unsupported_proof_mode")


@pytest.mark.parametrize(
    ("protocol_request", "blockers"),
    [
        ({"ensemble": "NPT"}, ("barostat",)),
        ({"ensemble": "NVT", "barostat": "monte_carlo"}, ("barostat",)),
        ({"ensemble": "NVT", "membrane_barostat": "semiisotropic"}, ("membrane_barostat",)),
    ],
)
def test_gpcrmd_protocol_gate_rejects_npt_and_barostat_requests(protocol_request, blockers):
    report = validate_gpcrmd_protocol_request(protocol_request)

    assert report.accepted is False
    assert report.blockers == blockers
    assert report.metadata["unsupported_protocol_blockers"] == list(blockers)

    with pytest.raises(ProtocolCompatibilityError, match=", ".join(blockers)) as exc_info:
        validate_gpcrmd_protocol_request(protocol_request, raise_on_blockers=True)
    assert exc_info.value.blockers == blockers


def test_run_minimize_then_nvt_fails_closed_before_npt_force_evaluation():
    positions, velocities, masses, cell, _ = _small_periodic_fixture()

    with pytest.raises(ProtocolCompatibilityError) as exc_info:
        run_minimize_then_nvt(
            positions,
            velocities,
            masses,
            _ExplodingPotential(),
            protocol=MinimizeThenNVTProtocol(
                ensemble="NPT",
                minimize_steps=0,
                equilibration_steps=0,
                production_steps=1,
            ),
            cell=cell,
        )

    assert exc_info.value.blockers == ("barostat", "unsupported_proof_mode")


def test_minimize_then_nvt_protocol_rejects_supported_npt_runtime_request():
    protocol = MinimizeThenNVTProtocol(
        ensemble="NPT",
        proof_mode="short_npt",
        barostat="monte_carlo",
        npt_barostat=True,
    )

    report = protocol.compatibility_report()

    assert report.accepted is False
    assert report.blockers == ("npt_requires_simulate_npt",)
    assert report.metadata["required_entry_point"] == "simulate_npt"
    with pytest.raises(ProtocolCompatibilityError, match="npt_requires_simulate_npt"):
        protocol.compatibility_report(raise_on_blockers=True)


@pytest.mark.parametrize("has_bonds", [True, False])
def test_protocol_auto_pressure_distinguishes_empty_constraints(has_bonds):
    positions, velocities, masses, cell, potential = _small_periodic_fixture()
    result = run_minimize_then_nvt(
        positions, velocities, masses, potential, cell=cell,
        constraints=DistanceConstraints([(0, 1)] if has_bonds else [], distances=1.2),
        protocol=MinimizeThenNVTProtocol(
            minimize_steps=0, equilibration_steps=0, production_steps=0
        ),
    )
    assert result.production.pressure_measured == (not has_bonds)
    assert result.protocol_metadata["pressure_diagnostics_reason"] == (
        "disabled_constraints_without_molecular_pressure" if has_bonds else None
    )


def test_protocol_explicit_invalid_pressure_fails_before_minimization():
    positions, velocities, masses, cell, _ = _small_periodic_fixture()
    with pytest.raises(ValueError, match="molecule_ids covering all constrained bonds"):
        run_minimize_then_nvt(
            positions, velocities, masses, _ExplodingPotential(), cell=cell,
            constraints=DistanceConstraints([(0, 1)], distances=1.2),
            pressure_diagnostics=True,
        )


def test_run_minimize_then_nvt_exposes_nvt_protocol_metadata():
    positions, velocities, masses, cell, potential = _small_periodic_fixture()

    result = run_minimize_then_nvt(
        positions,
        velocities,
        masses,
        potential,
        protocol=MinimizeThenNVTProtocol(
            minimize_steps=0,
            equilibration_steps=0,
            production_steps=2,
            dt=0.001,
            sample_interval=1,
            temperature=1.0,
            friction=0.1,
            seed=13,
            compile_force_evaluator=False,
        ),
        cell=cell,
    )

    assert np.isfinite(np.asarray(result.production.total_energy)).all()
    assert result.protocol_metadata["ensemble"] == "NVT"
    assert result.protocol_metadata["proof_mode"] == "short_nvt"
    assert result.protocol_metadata["barostat"] == "none"
    assert result.protocol_metadata["barostat_status"] == "not_required_for_nvt_proof"


@pytest.mark.parametrize("membrane_barostat", [True, "xy"])
def test_protocol_gate_rejects_berendsen_even_with_membrane_barostat(membrane_barostat):
    report = validate_md_protocol_request(
        {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "berendsen",
            "membrane_barostat": membrane_barostat,
        }
    )

    assert report.accepted is False
    assert "barostat" in report.blockers
    assert report.barostat == "berendsen"
    assert report.metadata["barostat"] == "berendsen"
    assert report.metadata["barostat_mode"] == "none"
    assert report.metadata["barostat_status"] == "unsupported_requested"


def test_run_minimize_then_nvt_advances_production_rng_offset():
    from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_nvt

    positions, velocities, masses, cell, potential = _small_periodic_fixture()
    protocol = MinimizeThenNVTProtocol(
        minimize_steps=0,
        equilibration_steps=4,
        production_steps=3,
        dt=0.001,
        sample_interval=1,
        temperature=1.0,
        friction=1.0,
        seed=19,
        compile_force_evaluator=False,
    )

    result = run_minimize_then_nvt(
        positions,
        velocities,
        masses,
        potential,
        protocol=protocol,
        cell=cell,
    )

    assert result.equilibration is not None
    assert result.equilibration.thermostat_metadata["rng_step_offset"] == 4
    assert result.production.thermostat_metadata["rng_step_offset"] == 7

    start_positions = result.production.sampled_positions[0]
    start_velocities = result.production.sampled_velocities[0]
    replayed = simulate_nvt(
        start_positions,
        start_velocities,
        masses=masses,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(
            dt=protocol.dt,
            steps=protocol.production_steps,
            sample_interval=1,
            diagnostic_interval=1,
            compile_force_evaluator=False,
        ),
        thermostat=LangevinThermostat(
            temperature=protocol.temperature,
            friction=protocol.friction,
            seed=protocol.seed,
            rng_step_offset=0,
        ),
    )
    assert not np.allclose(
        np.asarray(result.production.final_state.velocities),
        np.asarray(replayed.final_state.velocities),
        atol=1e-5,
    )
