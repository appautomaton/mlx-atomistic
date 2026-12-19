from dataclasses import asdict, replace

import numpy as np
import pytest

from mlx_atomistic.artifacts import _runtime_constraints_from_artifact
from mlx_atomistic.io import load_npz_trajectory, load_simulation_checkpoint
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.prep.runner import _constraint_solver_report, configure_prepared_pme, run_mlx
from mlx_atomistic.units import MDUnitSystem


@pytest.mark.parametrize(("requested", "effective"), [(40, 8), (4, 4)])
def test_prepared_constraint_report_uses_each_partition_limit(requested, effective):
    # One rigid water, a C-H bond, and a triangle outside the SHAKE star partition.
    constraints = _runtime_constraints_from_artifact(
        {
            "symbols": np.array(["O", "H", "H", "C", "H", "C", "C", "C"]),
            "water_mask": np.array([True] * 3 + [False] * 5),
            "masses": np.array([16, 1, 1, 12, 1, 12, 12, 12], dtype=np.float32),
        },
        np.array([[0, 1], [0, 2], [1, 2], [3, 4], [5, 6], [6, 7], [7, 5]], dtype=np.int32),
        np.array([0.9572, 0.9572, 1.5139, 1.09, 1.5, 1.5, 1.5], dtype=np.float32),
        system_atom_count=8,
        max_iterations=requested,
    )

    assert _constraint_solver_report(constraints, requested_max_iterations=requested) == {
        "requested_max_iterations": requested,
        "pair_count": 7,
        "solvers": [
            {
                "solver": "settle",
                "method": "analytic",
                "pair_count": 3,
                "effective_max_iterations": None,
            },
            {
                "solver": "shake_clusters",
                "method": "iterative",
                "pair_count": 1,
                "effective_max_iterations": effective,
            },
            {
                "solver": "distance",
                "method": "iterative",
                "pair_count": 3,
                "effective_max_iterations": effective,
            },
        ],
    }


@pytest.mark.integration
@pytest.mark.parametrize("constrained", [False, True])
def test_prepared_nvt_reports_unconstrained_and_uncapped_distance_runs(tmp_path, constrained):
    prepared = synthetic_prepared_system()
    if constrained:
        # An incomplete water topology selects the generic distance solver.
        prepared = replace(
            prepared,
            constraints=prepared.bonds,
            constraint_distance=prepared.bond_length,
            water_mask=np.array([True, True]),
        )
    trajectory = tmp_path / "trajectory.npz"
    run_mlx(
        prepared,
        out=trajectory,
        steps=1,
        sample_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        constraint_max_iterations=40,
    )

    metadata = load_npz_trajectory(trajectory).metadata
    assert metadata["constraint_max_iterations"] == 40
    assert metadata["constraint_solver_report"] == {
        "requested_max_iterations": 40,
        "pair_count": int(constrained),
        "solvers": [
            {
                "solver": "distance",
                "method": "iterative",
                "pair_count": 1,
                "effective_max_iterations": 40,
            }
        ]
        if constrained
        else [],
    }


@pytest.mark.integration
def test_prepared_npt_records_capped_shake_limit_and_preserves_checkpoint_identity(tmp_path):
    source = synthetic_prepared_system()
    prepared = replace(
        source,
        metadata=replace(
            source.metadata,
            units=asdict(MDUnitSystem()),
            compatibility_report={
                "production_force_field": True,
                "hydrogens_present": True,
                "hydrogen_count": 1,
                "supported_terms": [
                    "harmonic_bond",
                    "nonbonded_lj_coulomb",
                    "distance_constraint",
                ],
                "unsupported_terms": [],
            },
        ),
        symbols=np.array(["H", "O"]),
        masses=np.array([1.008, 15.999], dtype=np.float32),
        constraints=source.bonds,
        constraint_distance=source.bond_length,
        molecule_ids=np.array([0, 0], dtype=np.int32),
        cell_lengths=np.full(3, 24.0, dtype=np.float32),
    )
    prepared = configure_prepared_pme(prepared, grid_shape=(8, 8, 8))
    trajectory = tmp_path / "trajectory.npz"
    checkpoint = tmp_path / "checkpoint.npz"
    options = {
        "steps": 1,
        "sample_interval": 1,
        "barostat_interval": 1,
        "temperature": 1.0,
        "restraint_k": 0.0,
        "require_production": True,
        "protocol_overrides": {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "npt_barostat": True,
        },
    }
    result = run_mlx(
        prepared,
        out=trajectory,
        checkpoint_out=checkpoint,
        constraint_max_iterations=40,
        **options,
    )

    expected = {
        "requested_max_iterations": 40,
        "pair_count": 1,
        "solvers": [
            {
                "solver": "shake_clusters",
                "method": "iterative",
                "pair_count": 1,
                "effective_max_iterations": 8,
            }
        ],
    }
    assert result.nonbonded_report["constraint_solver_report"] == expected
    for output in (load_npz_trajectory(trajectory), load_simulation_checkpoint(checkpoint)):
        assert output.metadata["constraint_max_iterations"] == 40
        assert output.metadata["constraint_solver_report"] == expected
    # Both requests build the same capped solver but have distinct checkpoint identities.
    with pytest.raises(ValueError, match="force identity"):
        run_mlx(prepared, resume_checkpoint=checkpoint, constraint_max_iterations=8, **options)
