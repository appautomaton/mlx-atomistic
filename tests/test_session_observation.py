"""Small, file-free checks for streaming thermodynamic observations."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic import RetentionPolicy
from mlx_atomistic._session.observation import BoundedDiagnosticSummary
from mlx_atomistic.prep import simulation_from_prepared, synthetic_prepared_system


def _diagnostic(step, energy, pressure=None):
    return SimpleNamespace(
        step=step,
        time=0.001 * step,
        event_type="diagnostic",
        ensemble="nvt",
        potential_energy=energy,
        kinetic_energy=0,
        total_energy=energy,
        temperature=1,
        pressure=pressure,
        cell=None,
        constraint_max_error=0.0,
        pair_count=1,
        rebuild_count=0,
    )


def test_online_statistics_do_not_depend_on_retention_or_raw_second_moments():
    values = 1e12 + np.arange(64, dtype=np.float64)
    diagnostics = BoundedDiagnosticSummary(max_records=0)
    for i, value in enumerate(values):
        diagnostics(_diagnostic(i, value))
    stats = diagnostics.summary()["stats"]
    assert stats["total_energy"]["count"] == len(values)
    assert stats["total_energy"]["mean"] == values.mean()
    assert stats["total_energy"]["sample_variance"] == values.var(ddof=1)
    assert stats["pressure"]["count"] == 0
    assert stats["pressure"]["mean"] is None
    assert diagnostics.records() == []
    assert diagnostics.latest["step"] == 63


def test_observation_distinguishes_zero_missing_and_nonfinite_values():
    diagnostics = BoundedDiagnosticSummary(max_records=2, block_size=2)
    diagnostics(_diagnostic(0, 1.0, pressure=0.0))
    diagnostics(_diagnostic(1, np.nan, pressure=None))
    diagnostics(_diagnostic(2, 3.0, pressure=np.inf))
    summary = diagnostics.summary()
    json.dumps(summary, allow_nan=False)
    assert summary["stats"]["pressure"]["mean"] == 0.0
    assert summary["stats"]["pressure"]["latest"] is None
    assert summary["stats"]["pressure"]["count"] == 1
    assert summary["stats"]["pressure"]["nonfinite_count"] == 1
    assert summary["stats"]["total_energy"]["sample_variance"] == 2.0
    assert summary["stats"]["pressure"]["sample_variance"] is None
    assert diagnostics.block_means()[0]["total_energy"] == 1.0
    assert summary["partial_block_records"] == 1
    diagnostics.clear()
    assert diagnostics.block_means() == [] and not diagnostics.records()
    assert diagnostics.total_records == 0 and diagnostics.last_step is None


def test_blocks_span_segment_boundaries_and_evict_only_completed_history():
    def make():
        return simulation_from_prepared(
            synthetic_prepared_system(),
            temperature=1.0,
            seed=53,
            sample_interval=5,
            diagnostic_interval=1,
            retention=RetentionPolicy.none(max_diagnostic_records=2, diagnostic_block_size=3),
        )

    split, full = make(), make()
    rows = []
    full.run(
        13,
        reporters=[
            lambda e: rows.append(float(e.total_energy)) if e.event_type == "diagnostic" else None
        ],
    )
    split.run(7)
    assert split.diagnostics.summary()["partial_block_records"] == 2
    split.run(6)
    assert split.diagnostics.summary() == full.diagnostics.summary()
    assert split.diagnostics.block_means() == full.diagnostics.block_means()
    assert split.diagnostics.retained_records == 2
    blocks = split.diagnostics.block_means()
    assert [(b["start_step"], b["end_step"]) for b in blocks] == [(6, 8), (9, 11)]
    np.testing.assert_allclose(
        [b["total_energy"] for b in blocks], np.mean(np.reshape(rows[6:12], (2, 3)), axis=1)
    )
    assert split.diagnostics.summary()["stats"]["pressure"]["count"] == 0
    assert split.frames.retained_count == 0
    stream = io.StringIO()
    split.export(stream, fmt="json")
    assert json.loads(stream.getvalue())["diagnostics"]["completed_blocks"] == 4


@pytest.mark.parametrize("value", [False, 0, -1, 1.25])
def test_invalid_block_lengths_are_rejected(value):
    with pytest.raises(ValueError, match="diagnostic_block_size"):
        RetentionPolicy.none(diagnostic_block_size=value)
