"""Protocol guards for the small AMBER NPT volume comparison."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def parity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_openmm_mlx_npt_parity

    return run_openmm_mlx_npt_parity


def _run(parity, tmp_path, **kwargs):
    top, coords = parity.default_amber_fixture_paths(Path("."))
    return parity.run_npt_parity(prmtop_path=top, coords_path=coords, out_dir=tmp_path, **kwargs)


def test_npt_molecular_protocol_checks_membership_pairs_and_distances(parity):
    prepared = SimpleNamespace(
        molecule_ids=np.array([0, 0, 1, 1]),
        constraints=np.array([[0, 1], [2, 3]]),
        constraint_distance=np.array([1.09, 1.01], dtype=np.float32),
    )
    groups = [(3, 2), (0, 1)]
    constraints = [(3, 2, 1.01), (1, 0, 1.09)]
    parity._check_molecular_protocol(prepared, groups, constraints)
    with pytest.raises(ValueError, match="molecule"):
        parity._check_molecular_protocol(prepared, [(0, 2), (1, 3)], constraints)
    for invalid in ([], [(0, 2, 1.09), (2, 3, 1.01)], [(0, 1, 1.01), (2, 3, 1.09)]):
        with pytest.raises(ValueError, match="constraint"):
            parity._check_molecular_protocol(prepared, groups, invalid)


def test_npt_smoke_rejects_incompatible_pme_before_advancing(parity, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a mismatched PME request reached dynamics")

    monkeypatch.setattr(parity, "simulate_npt", unexpected)
    monkeypatch.setattr(parity, "_run_openmm_npt", unexpected)
    report = _run(parity, tmp_path, pme_config=parity.PMEParityConfig(assignment_order=2))
    assert not report.passed and report.status == "blocked"
    assert "PME" in report.blockers[0]
    assert report.volume_ratio_abs_delta is None


def test_npt_smoke_reference_mismatch_blocks_metrics(parity, tmp_path, monkeypatch):
    def wrong_membership(*, prepared, **kwargs):
        parity._check_molecular_protocol(prepared, [(i,) for i in range(22)], [])

    monkeypatch.setattr(parity, "_run_openmm_npt", wrong_membership)
    monkeypatch.setattr(parity, "simulate_npt", lambda *a, **kw: pytest.fail("unexpected MLX run"))
    report = _run(parity, tmp_path)
    assert report.status == "blocked" and not report.passed
    assert "molecule" in report.blockers[0]
    assert report.volume_ratio_abs_delta is None


def test_npt_smoke_uses_imported_molecules_and_checks_runtime_count(parity, tmp_path, monkeypatch):
    def reference(**kwargs):
        return {
            "platform": "Reference",
            "initial_volume_angstrom3": 64000.0,
            "final_volume_angstrom3": 64000.0,
        }

    def simulate(*args, **kwargs):
        np.testing.assert_array_equal(kwargs["molecule_ids"], np.zeros(22, dtype=np.int32))
        assert kwargs["constraints"].pairs.shape == (12, 2)
        assert np.expm1(kwargs["barostat"].max_log_volume_scale) == pytest.approx(0.01)
        (pme,) = (term for term in kwargs["force_terms"] if getattr(term, "pme_config", None))
        assert pme.use_dispersion_correction
        assert pme.pme_config.assignment_order == 5
        return SimpleNamespace(barostat_metadata={"molecule_count": 22})

    monkeypatch.setattr(parity, "_run_openmm_npt", reference)
    monkeypatch.setattr(parity, "simulate_npt", simulate)
    report = _run(parity, tmp_path)
    assert report.status == "blocked"
    assert "molecule" in report.blockers[0]
    assert report.volume_ratio_abs_delta is None


@pytest.mark.reference
def test_npt_smoke_matches_amber_reference_protocol(parity, tmp_path):
    pytest.importorskip("openmm")
    report = _run(parity, tmp_path)
    assert report.passed, report.blockers
    assert report.atom_count == 22
    assert report.molecule_count == 1
    assert report.constraint_count == 12
    assert report.pme_config["assignment_order"] == 5
    assert report.mlx_barostat_attempts == 1
    saved = json.loads((tmp_path / parity.REPORT_NAME).read_text())
    assert (saved["molecule_count"], saved["constraint_count"]) == (1, 12)
    assert saved["dispersion_correction"] is True
    assert saved["initial_volume_fraction"] == pytest.approx(0.01)
