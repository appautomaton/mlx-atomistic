"""Tests for the offline fixed-density PBE translation audit."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts/diagnose_pbe_translation.py"
_SPEC = importlib.util.spec_from_file_location("diagnose_pbe_translation", _SCRIPT)
assert _SPEC and _SPEC.loader
_audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_audit)

_CELL = np.array([[6.0, 0.0, 0.0], [2.0, 6.0, 0.0], [0.0, 3.0, 5.0]])


def _cosine_density() -> np.ndarray:
    wave = 0.1 + 0.09 * np.cos(6 * np.pi * np.arange(8) / 8)
    return np.broadcast_to(wave[:, None, None], (8, 8, 8))


def test_uniform_gas_at_unit_wigner_seitz_radius():
    rho = np.array([3 / (4 * np.pi)])
    per_electron = _audit._pbe_means(rho, np.zeros_like(rho)) / rho[0]
    np.testing.assert_allclose(per_electron, [-0.458165293283143, 0, -0.059773685807246, 0])
    report = _audit.diagnose(np.full((7, 9, 8), rho[0]), _CELL, [12], [0.025])
    for row in report["grids"]:
        assert row["max_abs_force_x_hartree_per_bohr"] < 1e-9
        assert row["max_electron_count_error"] < 1e-12


def test_rigid_shift_in_skew_cell_resolves_force_even_when_symmetry_hides_it():
    report = _audit.diagnose(_cosine_density(), _CELL, [8, 16, 40], [-0.0625, 0.038, 0.0625, 0.125])
    assert report["electron_count"] == pytest.approx(18.0)
    native, doubled, fine = report["grids"]
    samples = {s["shift_x_bohr"]: s for s in native["samples"]}

    # Direct differentiation of the sinusoid with phase 6πi/8 − πx and
    # |G|² = π²(1 + 1/9 + 1/25) fixes the force sign and all three gradient axes.
    components = samples[0.0625]["force_by_term_hartree_per_bohr"]
    assert components == pytest.approx(
        {
            "lda_exchange": -0.009521134899181,
            "gradient_exchange": 0.085321430954273,
            "pw92_correlation": -0.001215273340424,
            "gradient_correlation": -0.002281999998213,
        },
        abs=2e-8,
    )
    assert samples[0.0625]["force_x_hartree_per_bohr"] == pytest.approx(
        -samples[-0.0625]["force_x_hartree_per_bohr"], abs=1e-9
    )
    for shift in (0.0, 0.125):
        assert abs(samples[shift]["force_x_hartree_per_bohr"]) < 1e-9

    # The 0.0625 offset becomes a symmetry node at 16³. A second phase still
    # detects an appreciable error. Refinement reduces the sampled maximum.
    assert doubled["max_abs_force_x_hartree_per_bohr"] > 0.1
    assert fine["max_abs_force_x_hartree_per_bohr"] < 0.01
    for row in report["grids"]:
        assert row["max_electron_count_error"] < 1e-12


def test_rejects_unresolved_density_or_coarser_grid():
    with pytest.raises(ValueError, match="Nyquist"):
        _audit.diagnose(_cosine_density() + 0.001 * (-1.0) ** np.arange(8), _CELL, [16], [0.05])
    with pytest.raises(ValueError, match="shrink"):
        _audit.diagnose(_cosine_density(), _CELL, [7], [0.05])
    with pytest.raises(ValueError, match="nonzero translation"):
        _audit.diagnose(_cosine_density(), _CELL, [16], [0.0])


def test_cli_fingerprints_the_density_and_includes_unshifted_native_grid(tmp_path):
    path = tmp_path / "density.npy"
    np.save(path, _cosine_density().astype(np.float32))
    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--density",
            str(path),
            "--cell-bohr",
            *map(str, _CELL.ravel()),
            "--grids",
            "12",
            "--shifts-bohr",
            "0.0625",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    assert report["density_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["evidence"] == "project-derived"
    assert [row["fft_shape"] for row in report["grids"]] == [[8] * 3, [12] * 3]
    assert [s["shift_x_bohr"] for s in report["grids"][0]["samples"]] == [0, 0.0625]
