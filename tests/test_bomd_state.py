"""Compilation, stored results, and failed evaluations of Born-Oppenheimer MD."""

from __future__ import annotations

import sys
import weakref
from dataclasses import replace
from functools import partial

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import bomd
from mlx_atomistic.bomd import BOHR_TO_ANGSTROM, PeriodicDFTForceTerm
from mlx_atomistic.core import Cell
from mlx_atomistic.dft import (
    MonkhorstPackGrid,
    cubic_reciprocal_symmetry_operations,
    reduce_kpoint_mesh_by_symmetry,
)
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.protocols import MinimizeThenNVTProtocol, run_minimize_then_nvt
from mlx_atomistic.units import PRODUCTION_MD_UNITS
from tests.test_bomd import _fast_scf_config, _he_gth_pseudo
from tests.test_bomd_spin import _CELL_BOHR, _FIXED, _moved, _term
from tests.test_dft_upf_nlcc_scf import _asymmetric_triclinic_case

_BOX = 6.0 * BOHR_TO_ANGSTROM
_HELIUM = np.array([[1.2, 1.5, 1.4], [3.9, 4.2, 4.0]]) * BOHR_TO_ANGSTROM
_MASSES = mx.array([4.0026, 4.0026])


def _helium(**options) -> PeriodicDFTForceTerm:
    settings = {
        "pseudopotentials": _he_gth_pseudo(),
        "grid_shape": (8, 8, 8),
        "cutoff_hartree": 4.0,
        "scf_config": _fast_scf_config(),
        "cell": Cell.cubic(_BOX),
        "extrapolation_order": 2,
    }
    return PeriodicDFTForceTerm(**(settings | options))


def _new_term(spin) -> PeriodicDFTForceTerm:
    return _helium() if spin is None else _term(spin)


def _geometry(spin, step: float) -> np.ndarray:
    """Return a geometry near the start. One step moves an atom by 0.01 Angstrom."""

    if spin is not None:
        return _moved(step)
    positions = _HELIUM.copy()
    positions[0, 0] += 0.01 * step
    return positions


def _float32(positions: np.ndarray) -> np.ndarray:
    return positions.astype(np.float32).astype(np.float64)


def _copied(value) -> bytes | None:
    return None if value is None else np.asarray(value).tobytes()


def _state(term: PeriodicDFTForceTerm) -> dict[str, object]:
    """Copy everything in the term that a later call can see."""

    scf = term.last_scf_result
    sources = () if scf is None else scf.spin_channels or (scf,)
    return {
        "history": [[_copied(channel) for channel in step] for step in term._density_history],
        "positions": _copied(term._last_positions_ang),
        "cell": _copied(term._last_cell_ang),
        "assignment": term._last_assignment_key,
        "scf": id(scf),
        "scf arrays": [
            (
                _copied(source.density),
                [_copied(point.eigen._compact_coefficients.values) for point in source.kpoints],
            )
            for source in sources
        ],
        "cache key": term._cached_key,
        "cache": None
        if term._cached_output is None
        else [_copied(value) for value in term._cached_output],
        "records": term.scf_history,
        "force inputs": id(term._force_inputs),
    }


_FAILURES = {
    "SCF error": MemoryError,
    "SCF interrupt": KeyboardInterrupt,
    "not converged": RuntimeError,
    "force error": ValueError,
    "force interrupt": KeyboardInterrupt,
}


class _Solver:
    """Count the real SCF and force calls, and fail one of them on request."""

    def __init__(self, monkeypatch) -> None:
        self.scf: list[dict] = []
        self.forces: list[tuple] = []
        self.failure: str | None = None
        self.failed: list[str] = []
        run_scf, run_forces = bomd.run_periodic_scf, bomd.periodic_scf_forces

        def scf(system, **options):
            self.scf.append(options)
            if self.failure == "SCF error":
                self.fail()
            result = run_scf(system, **options)
            if self.failure == "SCF interrupt":
                self.fail()
            if self.failure == "not converged":
                self.failed.append(self.failure)
                return replace(result, converged=False, status="max_iterations")
            return result

        def forces(system, result):
            self.forces.append((system, result))
            if self.failure == "force error":
                self.fail()
            value = run_forces(system, result)
            if self.failure == "force interrupt":
                self.fail()
            return value

        monkeypatch.setattr(bomd, "run_periodic_scf", scf)
        monkeypatch.setattr(bomd, "periodic_scf_forces", forces)

    def fail(self) -> None:
        self.failed.append(self.failure)
        raise _FAILURES[self.failure](self.failure)

    @property
    def calls(self) -> tuple[int, int]:
        return len(self.scf), len(self.forces)


def _check_failure(solver: _Solver, failure: str, call) -> None:
    """Verify ``call`` stops at the injected failure and not for another reason."""

    solver.failure, solver.failed = failure, []
    message = "did not converge" if failure == "not converged" else failure
    with pytest.raises(_FAILURES[failure], match=message) as caught:
        call()
    assert caught.type is _FAILURES[failure]
    assert solver.failed == [failure]
    solver.failure = None


@pytest.fixture
def solver(monkeypatch) -> _Solver:
    return _Solver(monkeypatch)


def _config(steps: int, **options) -> SimulationConfig:
    return SimulationConfig(
        dt=0.0005,
        steps=steps,
        kinetic_energy_scale=PRODUCTION_MD_UNITS.kinetic_energy_scale,
        force_to_acceleration_scale=PRODUCTION_MD_UNITS.force_to_acceleration_scale,
        boltzmann_constant=PRODUCTION_MD_UNITS.boltzmann_constant,
        pressure_diagnostics=False,
        **options,
    )


def test_nve_runs_the_same_with_and_without_requested_compilation():
    """Verify the term stays outside ``mx.compile``. A trace has no positions to read."""

    velocities = mx.array([[1.5, -0.8, 0.4], [-1.5, 0.8, -0.4]])
    runs = []
    for options in ({}, {"compile_force_evaluator": False}, {"compile_force_evaluator": True}):
        result = simulate_nve(
            mx.array(_HELIUM, dtype=mx.float32),
            velocities,
            masses=_MASSES,
            cell=Cell.cubic(_BOX),
            force_terms=_helium(),
            config=_config(3, **options),
        )
        runs.append([np.asarray(result.sampled_positions), np.asarray(result.total_energy)])
    for run in runs[1:]:
        for values, reference in zip(run, runs[0], strict=True):
            np.testing.assert_array_equal(values, reference)


def test_minimize_then_nvt_runs_with_its_default_compilation():
    """Verify the protocol that requests compilation by default reaches production."""

    protocol = MinimizeThenNVTProtocol(
        minimize_steps=1, equilibration_steps=1, production_steps=1, dt=0.0005, sample_interval=1
    )
    assert protocol.compile_force_evaluator
    term = _helium()
    result = run_minimize_then_nvt(
        mx.array(_HELIUM, dtype=mx.float32),
        mx.zeros((2, 3)),
        _MASSES,
        term,
        protocol=protocol,
        cell=Cell.cubic(_BOX),
        unit_system=PRODUCTION_MD_UNITS,
        pressure_diagnostics=False,
    )
    assert int(result.production.final_state.step) == 1
    assert np.isfinite(np.asarray(result.production.final_state.positions)).all()


def _shift_in_place(array: mx.array) -> None:
    array += 1.0


def _shift_numpy_view(array: mx.array) -> None:
    view = np.asarray(array)
    view += 1.0


@pytest.mark.parametrize("change", (_shift_in_place, _shift_numpy_view))
def test_changing_a_returned_array_does_not_change_the_stored_result(solver, change):
    term = _helium()
    first = term.energy_forces(_HELIUM)
    expected = [np.array(value) for value in first]
    for value in first:
        change(value)
        mx.eval(value)
    assert not np.array_equal(np.asarray(first[1]), expected[1])

    for _ in range(2):
        again = (term.energy(_HELIUM), term.forces(_HELIUM), *term.energy_forces(_HELIUM))
        for value, reference in zip(again, expected * 2, strict=True):
            np.testing.assert_array_equal(np.asarray(value), reference)
            change(value)
            mx.eval(value)
    assert solver.calls == (1, 1)


def test_changing_the_input_does_not_change_the_stored_geometry(solver):
    term = _helium()
    positions = mx.array(_HELIUM, dtype=mx.float32)
    energy = float(term.energy_forces(positions)[0])
    positions += 0.02
    shifted = float(term.energy_forces(positions)[0])
    assert solver.calls == (2, 2)
    assert shifted != energy
    assert term.scf_history[-1].max_displacement_angstrom == pytest.approx(
        0.02 * np.sqrt(3.0), rel=1.0e-4
    )


@pytest.mark.parametrize("spin", (None, _FIXED), ids=("unpolarized", "spin"))
def test_a_failed_evaluation_leaves_the_state_as_it_was(solver, spin):
    """Verify a failure after a reset or a small step keeps the result and the warm start."""

    term, reference = _new_term(spin), _new_term(spin)
    for step in range(3):
        for item in (term, reference):
            item.energy_forces(_geometry(spin, step))
    kept = _geometry(spin, 2)
    expected = [np.array(value) for value in reference.energy_forces(kept)]
    before = _state(term)
    assert len(before["history"]) == 3

    small, jump = _geometry(spin, 3), kept.copy()
    jump[0, 2] += 0.8
    edges = np.diag([6.0] * 3) if spin is None else _CELL_BOHR
    stretched = Cell(edges * BOHR_TO_ANGSTROM * 1.02)
    for positions, cell in ((jump, None), (small, None), (kept, stretched), (kept[:1], None)):
        for failure in _FAILURES:
            _check_failure(solver, failure, partial(term.energy_forces, positions, cell))
            assert _state(term) == before, failure

    calls = solver.calls
    for value, result in zip(term.energy_forces(kept), expected, strict=True):
        np.testing.assert_array_equal(np.asarray(value), result)
    assert solver.calls == calls

    # The next step starts from the same densities and orbitals as without the failures.
    for step in (3, 4):
        results = [item.energy_forces(_geometry(spin, step)) for item in (term, reference)]
        for value, result in zip(*results, strict=True):
            np.testing.assert_array_equal(np.asarray(value), np.asarray(result))
    assert term.scf_history == reference.scf_history
    assert [record.warm_start_mode for record in term.scf_history[-2:]] == ["quadratic"] * 2


def _interrupted(call, line: int, method=PeriodicDFTForceTerm._evaluate) -> bool:
    """Interrupt ``call`` before the given line that ``method`` runs, if it gets that far."""

    seen = 0

    def count(frame, event, arg):
        nonlocal seen
        if event == "line":
            seen += 1
            if seen == line:
                raise KeyboardInterrupt
        return count

    def trace(frame, event, arg):
        return count if frame.f_code is method.__code__ else None

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        call()
    except KeyboardInterrupt:
        return True
    finally:
        sys.settrace(previous)
    return False


@pytest.mark.parametrize("move", (0.01, 0.8), ids=("small step", "jump"))
def test_an_interrupt_leaves_the_old_or_the_new_state(monkeypatch, solver, move):
    """Interrupt before every line of an evaluation and verify the state is never mixed."""

    term, reference, moved = _helium(), _helium(), _HELIUM.copy()
    moved[0, 0] += move
    term.energy_forces(_HELIUM)
    before = _state(term)
    reference.energy_forces(_HELIUM)
    reference.energy_forces(moved)
    # Repeat the last results, so that each of the many attempts takes no time.
    system, scf = solver.forces[-1]
    forces = bomd.periodic_scf_forces(system, scf)
    monkeypatch.setattr(bomd, "run_periodic_scf", lambda *args, **options: scf)
    monkeypatch.setattr(bomd, "periodic_scf_forces", lambda *args: forces)

    line = 1
    while _interrupted(lambda: term.energy_forces(moved), line) and _state(term) == before:
        line += 1
    assert line > 30
    assert _state(term) == _state(reference)


def test_a_step_appends_one_record_and_copies_no_earlier_one():
    term = _helium()
    records = term._scf_history
    for step in range(3):
        term.energy_forces(_geometry(None, step))
        assert term._scf_history is records
    assert term.scf_history == tuple(records)
    assert [record.step for record in records] == [0, 1, 2]


@pytest.mark.parametrize("move", (0.01, 0.8), ids=("small step", "jump"))
def test_one_old_result_stays_alive_until_the_new_one_is_complete(monkeypatch, move):
    term, moved = _helium(), _HELIUM.copy()
    moved[0, 0] += move
    term.energy_forces(_HELIUM)
    old = weakref.ref(term.last_scf_result)
    alive = []
    run_forces = bomd.periodic_scf_forces

    def forces(*args):
        alive.append(old() is not None)
        return run_forces(*args)

    monkeypatch.setattr(bomd, "periodic_scf_forces", forces)
    term.energy_forces(moved)
    assert alive == [True]
    assert old() is None
    assert len(term._density_history) == (2 if move < 0.5 else 1)


def test_a_small_step_that_failed_starts_again_from_the_same_density(solver):
    """Verify only `reset_history` gives the next attempt another start."""

    term, step = _helium(), _geometry(None, 1)
    term.energy_forces(_HELIUM)
    for _ in range(2):
        _check_failure(solver, "not converged", partial(term.energy_forces, step))
    first, second = (options["initial_density"] for options in solver.scf[-2:])
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

    term.reset_history()
    term.energy_forces(step)
    assert solver.scf[-1]["initial_density"] is None


@pytest.mark.parametrize("spin", (None, _FIXED), ids=("unpolarized", "spin"))
@pytest.mark.parametrize(
    "queries",
    (
        ("energy", "potential_energy"),
        ("energy", "energy", "forces", "forces", "energy"),
        ("energy", "energy_forces", "forces"),
        ("forces", "energy"),
        ("energy_forces", "energy", "forces"),
    ),
    ids="-".join,
)
def test_forces_are_calculated_once_and_only_when_asked_for(solver, spin, queries):
    expected = _new_term(spin).energy_forces(_geometry(spin, 0))
    scf_calls, force_calls = solver.calls

    term, wanted = _new_term(spin), 0
    for query in queries:
        result = getattr(term, query)(_geometry(spin, 0))
        reference = {"energy_forces": expected, "forces": expected[1:]}.get(query, expected[:1])
        for value, item in zip(
            result if isinstance(result, tuple) else (result,), reference, strict=True
        ):
            np.testing.assert_array_equal(np.asarray(value), np.asarray(item))
        wanted = int(wanted or "forces" in query)
        assert solver.calls == (scf_calls + 1, force_calls + wanted)
        assert len(term.scf_history) == 1
    if wanted:
        # The forces belong to the SCF of this term, and its inputs are no longer kept.
        assert solver.forces[-1][1].kpoints is term.last_scf_result.kpoints
        assert term._force_inputs is None


@pytest.mark.parametrize("failure", ("force error", "force interrupt"))
@pytest.mark.parametrize("spin", (None, _FIXED), ids=("unpolarized", "spin"))
def test_a_failure_in_the_later_forces_keeps_the_energy(solver, spin, failure):
    term, reference = _new_term(spin), _new_term(spin)
    expected = [np.array(value) for value in reference.energy_forces(_geometry(spin, 0))]
    term.energy(_geometry(spin, 0))
    before, scf_calls = _state(term), len(solver.scf)
    for query in (term.forces, term.energy_forces):
        _check_failure(solver, failure, partial(query, _geometry(spin, 0)))
        assert _state(term) == before
    np.testing.assert_array_equal(np.asarray(term.energy(_geometry(spin, 0))), expected[0])

    np.testing.assert_array_equal(np.asarray(term.forces(_geometry(spin, 0))), expected[1])
    assert len(solver.scf) == scf_calls
    assert term.scf_history == reference.scf_history


def test_an_interrupt_of_the_later_forces_leaves_the_old_or_the_new_state(solver):
    term, reference = _helium(), _helium()
    term.energy(_HELIUM)
    before, line = _state(term), 1
    while _interrupted(lambda: term.forces(_HELIUM), line) and _state(term) == before:
        line += 1
    reference.energy_forces(_HELIUM)
    expected = _state(reference) | {"scf": id(term.last_scf_result)}
    assert line > 10
    assert _state(term) == expected
    assert len(solver.scf) == 2


def test_a_failed_step_keeps_the_forces_that_are_still_to_come(solver):
    """Verify a failure at another geometry does not touch a stored energy without forces."""

    term, jump = _helium(), _HELIUM.copy()
    jump[0, 0] += 0.8
    term.energy(_HELIUM)
    before = _state(term)
    for failure in _FAILURES:
        _check_failure(solver, failure, partial(term.energy_forces, jump))
        assert _state(term) == before, failure
    scf_calls = len(solver.scf)
    forces = np.array(term.forces(_HELIUM))
    assert len(solver.scf) == scf_calls
    np.testing.assert_array_equal(forces, np.asarray(_helium().forces(_HELIUM)))


@pytest.mark.parametrize("spin", (None, _FIXED), ids=("unpolarized", "spin"))
def test_energy_calls_give_the_next_step_the_same_warm_start(solver, spin):
    """Verify later geometries after energy calls, and that none of them gets earlier forces."""

    term, reference = _new_term(spin), _new_term(spin)
    for step in range(4):
        energy, forces = reference.energy_forces(_geometry(spin, step))
        value = term.energy(_geometry(spin, step))
        np.testing.assert_array_equal(np.asarray(value), np.asarray(energy))
    assert term.scf_history == reference.scf_history
    assert [record.warm_start_mode for record in term.scf_history][1:] == [
        "reuse",
        "linear",
        "quadratic",
    ]
    assert solver.calls == (8, 4)
    np.testing.assert_array_equal(
        np.asarray(term.forces(_geometry(spin, 3))), np.asarray(forces)
    )
    system, result = solver.forces[-1]
    np.testing.assert_array_equal(
        system.positions, _float32(_geometry(spin, 3)) * bomd.ANGSTROM_TO_BOHR
    )
    assert result.kpoints is term.last_scf_result.kpoints

    # An earlier geometry needs its own SCF again.
    term.forces(_geometry(spin, 0))
    assert solver.calls == (9, 6)


def test_resetting_the_history_also_drops_the_forces_that_are_still_to_come(solver):
    term = _helium()
    term.energy(_HELIUM)
    term.reset_history()
    assert term._force_inputs is None
    term.forces(_HELIUM)
    assert solver.calls == (2, 1)


def test_an_energy_alone_still_refuses_a_symmetry_reduced_mesh():
    """Verify the refusal. The energy would be wrong once an atom leaves its symmetric site."""

    mesh = reduce_kpoint_mesh_by_symmetry(
        MonkhorstPackGrid((2, 2, 2)), cubic_reciprocal_symmetry_operations()
    )
    term = _helium(kpoint_mesh=mesh)
    for query in (term.energy, term.potential_energy, term.forces, term.energy_forces):
        with pytest.raises(ValueError, match="point-group symmetry"):
            query(_HELIUM)
    assert term.scf_history == ()


@pytest.mark.parametrize("release", (False, True), ids=("kept caches", "released caches"))
def test_later_forces_use_the_core_density_and_projectors_of_the_scf(tmp_path, solver, release):
    """Verify a UPF core correction, and projectors that were released between the two calls."""

    system, pseudo = _asymmetric_triclinic_case(tmp_path, nlcc_amplitude=0.25)
    settings = {
        "pseudopotentials": pseudo,
        "grid_shape": system.grid.shape,
        "cutoff_hartree": 5.0,
        "cell": Cell(np.asarray(system.grid.cell.matrix) * BOHR_TO_ANGSTROM),
    }
    positions = system.positions * BOHR_TO_ANGSTROM
    expected = _helium(**settings).forces(positions)
    term = _helium(**settings)
    term.energy(positions)
    assert term.last_scf_result._retained_nlcc_core is not None
    if release:
        term.last_scf_result.release_runtime_caches()
    np.testing.assert_array_equal(np.asarray(term.forces(positions)), np.asarray(expected))
    assert solver.calls == (2, 2)


@pytest.mark.parametrize("outer", ("forces", "energy_forces"))
@pytest.mark.parametrize("inner", ("energy", "energy_forces"))
def test_a_call_during_the_later_forces_keeps_its_own_result(monkeypatch, solver, outer, inner):
    """Verify each geometry keeps its result when a thread or signal handler also calls."""

    other, reference = _geometry(None, 1), _helium()
    expected = [
        [np.array(value) for value in reference.energy_forces(positions)]
        for positions in (_HELIUM, other)
    ]
    term, started = _helium(), []
    term.energy(_HELIUM)
    run_forces = bomd.periodic_scf_forces

    def forces(*args):
        value = run_forces(*args)
        if not started:
            started.append(inner)
            getattr(term, inner)(other)
        return value

    monkeypatch.setattr(bomd, "periodic_scf_forces", forces)
    result = getattr(term, outer)(_HELIUM)
    values = result if isinstance(result, tuple) else (result,)
    for value, item in zip(values, expected[0][-len(values) :], strict=True):
        np.testing.assert_array_equal(np.asarray(value), item)
    assert started == [inner]

    scf_calls = len(solver.scf)
    later = (term.energy(other), term.forces(other), *term.energy_forces(other))
    for value, item in zip(later, expected[1] * 2, strict=True):
        np.testing.assert_array_equal(np.asarray(value), item)
    assert len(solver.scf) == scf_calls
    assert term.scf_history == reference.scf_history


@pytest.mark.parametrize("spin", (None, _FIXED), ids=("unpolarized", "spin"))
def test_changing_the_density_of_the_last_result_does_not_change_the_later_forces(spin):
    expected = np.array(_new_term(spin).forces(_geometry(spin, 0)))
    term = _new_term(spin)
    term.energy(_geometry(spin, 0))
    result = term.last_scf_result
    # Shift every density by one grid plane, which keeps all electron counts and sums.
    for source in (result, *result.spin_channels):
        rho = source.density
        rho[...] = mx.roll(rho, 1, axis=0)
        mx.eval(rho)
    np.testing.assert_array_equal(np.asarray(term.forces(_geometry(spin, 0))), expected)


def test_the_later_forces_hold_no_copy_of_the_density():
    term = _helium()
    term.energy(_HELIUM)
    result = term.last_scf_result
    _, kept = term._force_inputs
    assert kept.density is not result.density
    assert np.shares_memory(np.asarray(kept.density), np.asarray(result.density))


def test_an_interrupted_reset_leaves_a_usable_state():
    """Interrupt before every line of `reset_history` and verify the next query for forces."""

    expected = np.array(_helium().forces(_HELIUM))
    empty, line, interrupted = _state(_helium()), 1, True
    while interrupted:
        term = _helium()
        term.energy(_HELIUM)
        before = _state(term)
        interrupted = _interrupted(term.reset_history, line, PeriodicDFTForceTerm.reset_history)
        after = _state(term)
        np.testing.assert_array_equal(np.asarray(term.forces(_HELIUM)), expected)
        assert after in (before, empty | {"records": before["records"]})
        line += 1
    assert line > 3
    assert after["cache key"] is None
