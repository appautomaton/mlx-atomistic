"""Numerical acceptance checks for the small-grid DFT diagnostics."""

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.dft import forces, stress
from mlx_atomistic.dft.occupations import FermiDiracOccupations
from mlx_atomistic.dft.scf import SCFConfig
from mlx_atomistic.dft.system import DFTSystem


@pytest.mark.parametrize("mode, count", [("unpolarized", 2.0), ("polarized", 1.0)])
def test_occupation_last_iteration_must_balance(mode, count):
    model = FermiDiracOccupations(count, temperature=1.0, spin_mode=mode, max_iterations=1)
    result = model.resolve([0, 2])
    assert result.electron_count == pytest.approx(count, abs=1e-10)
    assert np.sum(np.asarray(result.occupations)) == pytest.approx(count, abs=2e-7)
    with pytest.raises(RuntimeError, match="electron count.*residual="):
        replace(model, electron_count=count / 2).resolve([0, 2])
    with pytest.raises(ValueError, match="eigenvalues"):
        model.resolve([np.nan, 2])


@pytest.mark.parametrize(
    "name, value",
    [
        ("temperature", np.inf),
        ("electron_count", np.nan),
        ("tolerance", np.nan),
        ("tolerance", 0.0),
        ("max_iterations", -1),
        ("max_iterations", 1.5),
        ("max_iterations", True),
    ],
)
def test_invalid_occupation_controls(name, value):
    with pytest.raises(ValueError, match=name):
        replace(FermiDiracOccupations(1.0), **{name: value})


@pytest.fixture
def atom():
    return DFTSystem.one_center(grid_shape=(4, 4, 4))


@pytest.mark.parametrize(
    "fn, label",
    [
        (forces.scf_total_energy_forces, "force reference"),
        (stress.finite_difference_stress, "stress axis 0"),
    ],
)
def test_derivative_requires_scf_convergence(atom, fn, label):
    with pytest.raises(RuntimeError, match=label + ".*max_iterations.*residual"):
        fn(atom, config=SCFConfig(max_iterations=1, solver="dense"))
    ok = fn(atom)
    assert len(ok.samples) == 3
    for sample in ok.samples:
        assert np.isfinite([sample["residual_minus"], sample["residual_plus"]]).all()


@pytest.mark.parametrize(
    "module, fn, index, label",
    [
        (forces, forces.scf_total_energy_forces, 3, "force center 0 axis 0"),
        (stress, stress.finite_difference_stress, 2, "stress axis 0"),
    ],
)
@pytest.mark.parametrize("failure", ["budget", "nonfinite"])
def test_failed_minus_side_stops_immediately(monkeypatch, atom, module, fn, index, label, failure):
    solve = module.run_scf
    calls = 0

    def failed_side(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = solve(*args, **kwargs)
        assert result.converged
        if calls != index:
            return result
        if failure == "budget":
            return replace(result, converged=False, status="max_iterations")
        return replace(result, total_energy=np.nan)

    monkeypatch.setattr(module, "run_scf", failed_side)
    with pytest.raises(RuntimeError, match=label + r" \(-\).*residual"):
        fn(atom)
    assert calls == index
