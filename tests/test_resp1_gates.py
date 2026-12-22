"""Check the RESP-1 gate script on the CPU: analysis, limits and time limit.

The tests marked ``data`` use the released weights. They inject wrong physics and require
the gates to reject it.
"""

import argparse
import importlib.util
import json
import os
import signal
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import mlmm
from tests.helpers.mlmm_alanine import displaced_positions, load_full_system

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_resp1_gates.py"
LENGTHS = np.array([10.0, 11.0, 12.0])


@pytest.fixture(scope="module")
def gates():
    """Import the script and restore the import path and the variable that it sets."""

    previous = os.environ.get("MLX_ENABLE_TF32")
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("run_resp1_gates_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        assert os.environ["MLX_ENABLE_TF32"] == "0"
        yield module
    finally:
        sys.path.remove(str(SCRIPT.parent))
        sys.modules.pop("run_mlmm_gate8_nve", None)
        if previous is None:
            os.environ.pop("MLX_ENABLE_TF32", None)
        else:
            os.environ["MLX_ENABLE_TF32"] = previous


def _oscillators(frames=401, step=0.5):
    """Return a path of three quartic wells that crosses the box edge, with exact forces.

    The trapezoidal rule has no error for a linear force, so springs would test nothing.
    """

    times = step * np.arange(frames)[:, None]
    phase = np.array([[0.3, 1.1, 2.0]])
    rates = np.array([[0.35, 0.2, 0.05]])
    offset = 0.4 * np.cos(rates * times + phase)
    stiffness = np.array([50.0, 80.0, 200.0])
    energies = np.sum(stiffness * offset**4, axis=1)
    forces = -4.0 * (stiffness * offset**3)[:, None]
    # The equilibrium lies on the box corner, so the wrapped path jumps by whole edges.
    return np.mod(offset, LENGTHS)[:, None], energies, forces


def test_locked_protocol(gates):
    assert gates.TIME_LIMIT_S == 300
    assert gates.WORK_RATIO_RANGE == (3.0, 4.5)
    lengths_ps = (
        gates.EQUILIBRATION_STEPS * gates.NVE_DT_PS,
        gates.WORK_STEPS * gates.WORK_DT_PS,
        gates.NVE_STEPS * gates.NVE_DT_PS,
    )
    assert lengths_ps == pytest.approx((2.0, 1.0, 5.0))
    assert (gates.WORK_DT_PS, gates.NVE_DT_PS) == (0.00025, 0.0005)
    assert gates.DRIFT_LIMIT_KJ_MOL_PS == 0.1
    assert 2 * gates.NVE_STEPS // gates.FRAME_PERIOD_STEPS == 200
    # Another import could hide a wrong value or a late assignment.
    source = SCRIPT.read_text()
    assert source.index('os.environ["MLX_ENABLE_TF32"] = "0"') < source.index("import mlx.core")


def test_consistent_force_gives_second_order_and_a_wrong_force_does_not(gates):
    # A smooth force needs many intervals for each period, and the ratio then tends to 4.
    path, energies, forces = _oscillators()
    good = gates.compare_strides(path, energies, forces, LENGTHS)
    assert good["ratio"] == pytest.approx(4.0, abs=0.1)
    wrong = forces.copy()
    wrong[:, :, 1] *= 0.9
    bad = gates.compare_strides(path, energies, wrong, LENGTHS)
    assert bad["ratio"] < 1.5
    assert bad["fine_rms_kj_mol"] > 5.0 * good["fine_rms_kj_mol"]
    # Both series must end at the end of the path.
    whole = gates.work_energy_error(path, energies, forces, LENGTHS, stride=1)
    assert good["fine_errors_kj_mol"][-1] == whole[-1]
    assert len(good["fine_errors_kj_mol"]) == len(good["coarse_errors_kj_mol"]) == 200


def test_error_is_the_energy_change_plus_the_work(gates):
    # A constant force has no trapezoidal error at all.
    path = np.cumsum(np.full((5, 2, 3), 0.25), axis=0) + 9.4
    forces = np.broadcast_to(np.array([1.0, -2.0, 0.5]), path.shape)
    energies = -np.sum(forces * path, axis=(1, 2))
    wrapped = np.mod(path, LENGTHS)
    for stride in (1, 2):
        error = gates.work_energy_error(wrapped, energies, forces, LENGTHS, stride=stride)
        assert error.shape == (4 // stride,)
        np.testing.assert_allclose(error, 0.0, atol=1.0e-12)
    shifted = gates.work_energy_error(wrapped, 2.0 * energies, forces, LENGTHS, stride=1)
    np.testing.assert_allclose(shifted, energies[1:] - energies[0], atol=1.0e-12)


def _run(slope=0.0, raw=0.0, finite=True, extent=9.0):
    return {
        "all_finite": finite,
        "max_solute_extent_angstrom": extent,
        "drift": {"slope_kj_mol_ps": raw},
        "drift_without_cutoff_steps": {"slope_kj_mol_ps": slope},
    }


@pytest.mark.parametrize(
    ("ratio", "run", "passed"),
    [
        (4.0, _run(), True),
        (3.0, _run(slope=-0.1, raw=5.0), True),
        (4.5, _run(slope=0.1), True),
        (2.99, _run(), False),
        (4.51, _run(), False),
        (float("nan"), _run(), False),
        (4.0, _run(slope=-0.101), False),
        (4.0, _run(slope=float("nan")), False),
        (4.0, _run(finite=False), False),
        (4.0, _run(extent=12.0), False),
    ],
)
def test_gate_r6_limits(gates, ratio, run, passed):
    work = {"path": {"ratio": ratio}, "first_part_without_charge_response": {"ratio": 1.0}}
    result = gates.evaluate_r6(work, {"control": _run(), "dynamic": run})
    assert result["passed"] is passed


@pytest.mark.parametrize(("without", "passed"), [(1.0, True), (4.0, False), (float("nan"), False)])
def test_gate_r6_needs_a_rejected_wrong_force(gates, without, passed):
    work = {"path": {"ratio": 4.0}, "first_part_without_charge_response": {"ratio": without}}
    assert gates.evaluate_r6(work, {"dynamic": _run()})["passed"] is passed


def test_block_error_uses_five_blocks(gates):
    values = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], 20)
    result = gates.statistics(values)
    assert result["mean"] == 2.0
    assert result["block_standard_error"] == pytest.approx(np.sqrt(2.5 / 5.0))


def test_time_limit_writes_an_incomplete_report(gates, tmp_path, monkeypatch):
    def endless(directory, model_dir):
        # A fallback that catches every ordinary exception must not swallow the alarm.
        while True:
            try:
                signal.pause()
            except Exception:
                continue

    monkeypatch.setattr(gates, "TIME_LIMIT_S", 1)
    monkeypatch.setattr(gates, "build_arms", endless)
    monkeypatch.setattr(gates.mx, "set_default_device", lambda device: None)
    monkeypatch.setattr(gates.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(gates.gate8, "provenance", lambda model_dir: {})
    # The power query needs macOS.
    monkeypatch.setattr(gates.gate8, "power_state", dict)
    monkeypatch.setattr(sys, "argv", ["run_resp1_gates.py", "r7", "--output-dir", str(tmp_path)])
    previous = signal.getsignal(signal.SIGALRM)
    try:
        assert gates.main() == 1
    finally:
        signal.signal(signal.SIGALRM, previous)
    report = json.loads((tmp_path / "gate-r7-report.json").read_text())
    assert (report["status"], report["gate"]) == ("incomplete", None)


# --- The gates on real weights ---------------------------------------------------------


@pytest.fixture(scope="module")
def systems(gates, tmp_path_factory):
    if not gates.RESP1_DIR.is_dir():
        pytest.skip(f"no converted weights under {gates.RESP1_DIR}")
    return gates.build_arms(tmp_path_factory.mktemp("arms"), gates.RESP1_DIR)


def _scaled_part(name, on_energy, on_solute, on_water):
    """Return a replacement for one part of the coupling with scaled results."""

    original = getattr(mlmm.AceFFRespSoluteForceTerm, name)

    def part(self, positions, lengths):
        potential, forces = original(self, positions, lengths)

        def scaled(difference):
            solute, water = forces(difference)
            return on_solute * solute, on_water * water

        return on_energy * potential, scaled

    return part


def _inject(fault, systems, monkeypatch):
    term = mlmm.AceFFRespSoluteForceTerm
    if fault == "no charge response":
        original = mlmm.tensornet2_energy_forces
        monkeypatch.setattr(
            mlmm,
            "tensornet2_energy_forces",
            lambda *args, charge_cotangent, **options: original(*args, **options),
        )
    elif fault == "static arm keeps classical charges":
        charges = systems["arms"]["static"]._classical_charges
        monkeypatch.setattr(systems["arms"]["static"], "static_charges", charges)
    elif fault is not None:
        name, *scales = {
            "wrong sign": ("_direct_part", -1.0, -1.0, -1.0),
            "reciprocal part doubled": ("_reciprocal_part", 2.0, 2.0, 2.0),
            "reciprocal forces doubled": ("_reciprocal_part", 1.0, 2.0, 2.0),
            "reciprocal part missing": ("_reciprocal_part", 0.0, 0.0, 0.0),
            "no reaction on water": ("_reciprocal_part", 1.0, 1.0, 0.0),
        }[fault]
        monkeypatch.setattr(term, name, _scaled_part(name, *scales))


@pytest.mark.data
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "no charge response",
        "wrong sign",
        "reciprocal part doubled",
        "reciprocal forces doubled",
        "reciprocal part missing",
        "no reaction on water",
        "static arm keeps classical charges",
    ],
)
def test_gate_r7_rejects_wrong_physics(gates, systems, fault, tmp_path, monkeypatch):
    args = argparse.Namespace(output_dir=tmp_path, smoke=False)
    frames = np.repeat(displaced_positions(load_full_system())[None], 5, axis=0)
    np.savez(
        tmp_path / "gate-r6-frames.npz",
        positions=frames.astype(np.float32),
        source=["dynamic"] * 5,
    )
    monkeypatch.setattr(gates, "REFERENCE_FRAMES", 1)
    _inject(fault, systems, monkeypatch)
    report = {}
    gates.run_r7(systems, args, report)
    assert report["fp64_frames"] == 1
    assert report["gate"]["passed"] is (fault is None), report["errors"]


@pytest.mark.data
def test_work_of_the_real_term_has_second_order_error(gates, systems):
    # A straight path that bends the solute. No dynamics are needed.
    start = displaced_positions(load_full_system())
    direction = np.zeros_like(start)
    direction[gates.SOLUTE] = np.random.default_rng(8).normal(0.0, 0.1, (22, 3))
    path = start + np.linspace(0.0, 1.0, 41)[:, None, None] * direction
    measured = gates.measure_work(systems, path.astype(np.float32))
    low, high = gates.WORK_RATIO_RANGE
    assert low < measured["path"]["ratio"] < high
    assert not low < measured["first_part_without_charge_response"]["ratio"] < high
    assert systems["arms"]["static"].static_charges.shape == (22,)
    np.testing.assert_array_equal(
        np.asarray(systems["arms"]["static"].static_charges),
        systems["static_charges"].astype(np.float32),
    )
    assert mx.default_device() == mx.cpu
