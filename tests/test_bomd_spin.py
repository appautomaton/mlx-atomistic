"""Density warm starts of spin-polarized Born-Oppenheimer MD."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import bomd
from mlx_atomistic.bomd import BOHR_TO_ANGSTROM, PeriodicDFTForceTerm
from mlx_atomistic.core import Atoms, Cell
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    run_periodic_scf,
)
from tests.helpers.metal import metal_device
from tests.test_dft_spin_frozen_stress import _local_h_gth, _proj_h_gth

_CELL_BOHR = np.array(((5.0, 0.0, 0.0), (0.5, 4.8, 0.0), (0.2, 0.4, 5.1)))
_POSITIONS = np.array(((0.9, 1.1, 0.8), (2.4, 1.5, 1.3), (3.1, 3.2, 3.0))) * BOHR_TO_ANGSTROM
_FIXED = PeriodicCollinearSpinConfig(mode="fixed_magnetization", magnetization=1.0)
_UNCONSTRAINED = PeriodicCollinearSpinConfig(
    mode="unconstrained", magnetization=None, initial_magnetization=1.0
)
_GAMMA = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))


def _config(spin: PeriodicCollinearSpinConfig | None) -> PeriodicSCFConfig:
    is_fixed = spin is None or spin.mode == "fixed_magnetization"
    return PeriodicSCFConfig(
        max_iterations=80,
        min_iterations=2,
        density_tolerance=1.0e-5,
        energy_tolerance=1.0e-6,
        orbital_tolerance=1.0e-5,
        mixing_beta=0.6,
        mixer="spin_diis" if spin is _FIXED else "diis",
        smearing=None if is_fixed else PeriodicFermiDiracSmearing(0.01),
        spin=spin,
        davidson=PeriodicDavidsonConfig(
            max_iterations=50, tolerance=1.0e-5, max_subspace_size=20
        ),
    )


def _term(spin: PeriodicCollinearSpinConfig | None, **options) -> PeriodicDFTForceTerm:
    settings = {
        "pseudopotentials": _local_h_gth(),
        "grid_shape": (7, 7, 7),
        "cutoff_hartree": 2.0,
        "cell": Cell(_CELL_BOHR * BOHR_TO_ANGSTROM),
        "n_bands": 2 if spin is _FIXED else 3,
        "scf_config": _config(spin),
        "extrapolation_order": 2,
    }
    return PeriodicDFTForceTerm(**(settings | options))


def _record_scf(monkeypatch) -> list[tuple]:
    """Record the inputs and the result of every SCF that the force term starts."""

    calls: list[tuple] = []

    def recorded(system, **options):
        result = run_periodic_scf(system, **options)
        calls.append((system, options, result))
        return result

    monkeypatch.setattr(bomd, "run_periodic_scf", recorded)
    return calls


def _moved(step: int) -> np.ndarray:
    positions = _POSITIONS.copy()
    positions[0, 0] += 0.01 * step
    positions[2, 1] -= 0.005 * step
    return positions


def _count(density: mx.array, system: PeriodicDFTSystem) -> float:
    return float(np.sum(np.asarray(density), dtype=np.float64) * system.grid.dv)


@pytest.mark.parametrize("spin", (_FIXED, _UNCONSTRAINED), ids=lambda spin: spin.mode)
def test_spin_bomd_carries_the_polarization_to_the_next_step(monkeypatch, spin):
    """Verify both channels are extrapolated. One ratio for the grid restarted the spin density."""

    calls = _record_scf(monkeypatch)
    term = _term(spin)
    for step in range(5):
        term.energy_forces(_moved(step))
    modes = [record.warm_start_mode for record in term.scf_history]
    assert modes == ["cold", "reuse", "linear", "quadratic", "quadratic"]
    assert calls[0][1].get("initial_spin_densities") is None

    weights = {1: (1.0,), 2: (2.0, -1.0), 3: (3.0, -3.0, 1.0), 4: (3.0, -3.0, 1.0)}
    for step in range(1, 5):
        system, options, result = calls[step]
        assert options["initial_density"] is None
        guess = options["initial_spin_densities"]
        for channel, density in enumerate(guess):
            previous = [
                calls[step - 1 - back][2].spin_channels[channel].density
                for back in range(len(weights[step]))
            ]
            expected = sum(
                w * np.asarray(rho, dtype=np.float64)
                for w, rho in zip(weights[step], previous, strict=True)
            )
            count = sum(
                w * _count(rho, system) for w, rho in zip(weights[step], previous, strict=True)
            )
            assert float(mx.min(density)) >= 0.0
            assert _count(density, system) == pytest.approx(count, abs=1.0e-5)
            np.testing.assert_allclose(np.asarray(density), expected, rtol=0.0, atol=1.0e-5)
        assert sum(_count(rho, system) for rho in guess) == pytest.approx(3.0, abs=1.0e-5)
        moment = _count(guess[0], system) - _count(guess[1], system)
        if spin is _FIXED:
            assert moment == pytest.approx(1.0, abs=1.0e-5)
        else:
            assert 0.9 < moment < 0.999

        if step not in (1, 4):
            continue
        # The former seed: the same total, split with one ratio.
        split = run_periodic_scf(
            system,
            **{
                **options,
                "initial_spin_densities": None,
                "initial_density": guess[0] + guess[1],
            },
        )
        assert result.total_energy == pytest.approx(split.total_energy, abs=2.0e-6)
        assert result.history[0]["density_residual"] < 0.1 * split.history[0]["density_residual"]
        assert result.iterations < split.iterations


@pytest.mark.gpu
def test_spin_bomd_on_metal_matches_cpu(monkeypatch):
    """Verify the extrapolated channels, energies, and forces of three steps on Metal."""

    calls = _record_scf(monkeypatch)
    recorded = bomd.run_periodic_scf
    devices = []

    def on_device(*args, **options):
        result = recorded(*args, **options)
        devices.append(mx.default_device().type)
        return result

    monkeypatch.setattr(bomd, "run_periodic_scf", on_device)

    def forces_of_three_steps():
        term = _term(_FIXED)
        forces = [np.asarray(term.energy_forces(_moved(step))[1]) for step in range(3)]
        assert max(term.scf_iterations[1:]) < term.scf_iterations[0]
        return forces

    on_cpu = forces_of_three_steps()
    with metal_device(monkeypatch):
        on_metal = forces_of_three_steps()
    assert devices == [mx.DeviceType.cpu] * 3 + [mx.DeviceType.gpu] * 3
    for step in range(3):
        cpu, metal = calls[step], calls[3 + step]
        assert metal[2].total_energy == pytest.approx(cpu[2].total_energy, abs=2.0e-6)
        if step:
            guesses = (calls[index][1]["initial_spin_densities"] for index in (step, 3 + step))
            for density, reference in zip(*guesses, strict=True):
                np.testing.assert_allclose(
                    np.asarray(density), np.asarray(reference), rtol=0.0, atol=2.0e-5
                )
        # In kJ/mol per Angstrom.
        np.testing.assert_allclose(on_metal[step], on_cpu[step], rtol=0.0, atol=0.1)


def test_spin_bomd_resets_both_channels(monkeypatch):
    """Verify a jump, another assignment, and another atom count restart both channels."""

    calls = _record_scf(monkeypatch)
    term = _term(
        _FIXED,
        pseudopotentials={"H": _local_h_gth(), "D": _proj_h_gth()},
        max_extrapolation_displacement_angstrom=0.3,
    )

    def evaluate(symbols: str, positions: np.ndarray):
        atoms = Atoms.from_sequences(list(symbols), positions, masses=[1.0] * len(symbols))
        term.energy_forces(atoms)
        return term.scf_history[-1], calls[-1][1]

    jumped = _moved(1)
    jumped[1, 2] += 0.6
    evaluate("HDH", _moved(0))
    for symbols, positions, reason in (
        ("HDH", jumped, "displacement_exceeded"),
        ("DHH", jumped, "pseudopotential_assignment_changed"),
        ("D", jumped[:1], "atom_count_changed"),
    ):
        record, options = evaluate(symbols, positions)
        assert (record.reset_reason, record.warm_start_mode) == (reason, "cold")
        assert options["initial_density"] is None
        assert options.get("initial_spin_densities") is None
        assert len(term._density_history) == 1

        # A small step after the reset uses the new state only.
        nudged = positions.copy()
        nudged[0, 0] += 0.01
        record, options = evaluate(symbols, nudged)
        assert (record.reset_reason, record.warm_start_mode) == (None, "reuse")
        expected = [channel.density for channel in calls[-2][2].spin_channels]
        for density, source in zip(options["initial_spin_densities"], expected, strict=True):
            np.testing.assert_array_equal(np.asarray(density), np.asarray(source))


def test_unpolarized_bomd_keeps_its_total_density_start(monkeypatch):
    """Verify the guess is still the extrapolated total, clamped and scaled as before."""

    calls = _record_scf(monkeypatch)
    helium = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.55,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.55, ((0.5,),)),),
    )
    term = _term(None, pseudopotentials=helium)
    for step in range(4):
        term.energy_forces(_moved(step))
    rho = [mx.real(mx.array(result.density)).astype(mx.float32) for _, _, result in calls]
    raw = (None, rho[0], 2.0 * rho[1] - rho[0], 3.0 * rho[2] - 3.0 * rho[1] + rho[0])
    for step, (system, options, _) in enumerate(calls):
        assert options.get("initial_spin_densities") is None
        assert (options["initial_coefficients"] is not None) == (step > 0)
        if step < 2:
            expected = raw[step]
        else:
            clamped = mx.maximum(raw[step], 0.0)
            integral = float(mx.sum(clamped) * system.grid.dv)
            expected = clamped * (system.electron_count / integral)
        if expected is None:
            assert options["initial_density"] is None
        else:
            np.testing.assert_array_equal(
                np.asarray(options["initial_density"]), np.asarray(expected)
            )


def test_extrapolated_channels_stay_non_negative_and_keep_their_counts():
    """Verify clamping does not move electrons between channels, and a channel can be empty."""

    first = mx.array([[[1.0, 3.0]], [[2.0, 2.0]]])
    last = mx.array([[[0.25, 3.75]], [[2.0, 2.0]]])
    empty = mx.zeros_like(first)
    history = deque([(first, empty), (last, empty)])
    guess, mode = bomd._extrapolate_density(history, order=1, electron_count=8.0, dv=1.0)
    assert mode == "linear"
    up, down = guess
    assert float(mx.min(up)) == 0.0
    assert float(mx.sum(up)) == pytest.approx(8.0, rel=1.0e-6)
    np.testing.assert_array_equal(np.asarray(down), 0.0)

    broken = deque([(first, empty), (mx.full(first.shape, float("nan")), empty)])
    guess, mode = bomd._extrapolate_density(broken, order=1, electron_count=8.0, dv=1.0)
    assert mode == "reuse"
    assert guess is broken[-1]


def test_scf_reaches_antiparallel_atoms_only_from_channel_densities():
    """Verify opposite moments survive. They have no net moment, so one ratio cannot start them."""

    shape = (16, 10, 10)
    system = PeriodicDFTSystem(
        (12.0, 7.0, 7.0), shape, ((3.0, 3.5, 3.5), (9.0, 3.5, 3.5)), _local_h_gth()
    )
    options = {
        "cutoff_hartree": 2.5,
        "kpoint_mesh": _GAMMA,
        "n_bands": 1,
        "config": _config(PeriodicCollinearSpinConfig(magnetization=0.0)),
    }

    def moments(result) -> np.ndarray:
        halves = np.asarray(result.magnetization_density).reshape(2, -1)
        return halves.sum(axis=1) * system.grid.dv

    unpolarized = run_periodic_scf(system, **options)
    np.testing.assert_allclose(moments(unpolarized), 0.0, atol=1.0e-5)

    rho = np.asarray(unpolarized.density)
    left = np.zeros(shape)
    left[:8] = 1.0
    seed = [mx.array(rho * part, dtype=mx.float32) for part in (0.1 + 0.8 * left, 0.9 - 0.8 * left)]
    polarized = run_periodic_scf(system, initial_spin_densities=seed, **options)
    assert polarized.converged
    assert polarized.total_energy < unpolarized.total_energy - 0.01
    assert moments(polarized)[0] > 0.7
    assert moments(polarized)[1] < -0.7

    channels = [channel.density for channel in polarized.spin_channels]
    restarted = run_periodic_scf(system, initial_spin_densities=channels, **options)
    assert restarted.iterations < polarized.iterations
    np.testing.assert_allclose(moments(restarted), moments(polarized), atol=2.0e-3)


def test_scf_checks_and_scales_supplied_channel_densities():
    """Verify the electron counts of both modes, and the refusal of unusable input."""

    system = PeriodicDFTSystem(
        _CELL_BOHR, (7, 7, 7), _POSITIONS / BOHR_TO_ANGSTROM, _local_h_gth()
    )
    ones = mx.ones(system.grid.shape)
    options = {"cutoff_hartree": 2.0, "kpoint_mesh": _GAMMA, "n_bands": 3}

    def scaled(spin, channels):
        from mlx_atomistic.dft._periodic_scf_engine import _PeriodicSCFController

        parts = _PeriodicSCFController._scaled_spin_densities(system, channels, spin)
        return [_count(part, system) for part in parts]

    assert scaled(_FIXED, (ones, 5.0 * ones)) == pytest.approx([2.0, 1.0], rel=1.0e-6)
    assert scaled(_UNCONSTRAINED, (ones, 5.0 * ones)) == pytest.approx([0.5, 2.5], rel=1.0e-6)
    full = PeriodicCollinearSpinConfig(magnetization=3.0)
    assert scaled(full, (ones, 0.0 * ones)) == pytest.approx([3.0, 0.0], rel=1.0e-6)

    pair = (ones, ones)
    no_spin = replace(_config(_UNCONSTRAINED), spin=None)
    for spin, guess, message in (
        (None, {"initial_spin_densities": pair}, "requires a collinear spin"),
        (_FIXED, {"initial_spin_densities": pair, "initial_density": ones}, "mutually exclusive"),
        (_FIXED, {"initial_spin_densities": (ones,)}, "up and down"),
        (_FIXED, {"initial_spin_densities": (ones, ones[:2])}, "shape"),
        (_FIXED, {"initial_spin_densities": (ones, 0.0 * ones)}, "empty channel"),
        (_FIXED, {"initial_spin_densities": (ones, float("nan") * ones)}, "positive electron"),
    ):
        with pytest.raises(ValueError, match=message):
            run_periodic_scf(
                system, config=no_spin if spin is None else _config(spin), **guess, **options
            )
