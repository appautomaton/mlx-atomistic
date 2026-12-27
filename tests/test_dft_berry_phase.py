"""Occupied Berry phase of two identical orbitals with known centers on a tiny grid."""

from __future__ import annotations

from dataclasses import replace
from math import pi, remainder

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, dft
from mlx_atomistic.dft import berry_phase
from mlx_atomistic.dft._periodic_models import PeriodicBandPointResult, PeriodicEigenResult

_CUTOFF = 4.0
_LENGTHS = (6.0, 5.0, 5.5)
_CENTERS = (0.15, 0.55)
_ENERGIES = (-0.6, -0.5, 0.1)


def _bands(
    axis=0, steps=(-2, -1, 0, 1, 2), size=5, *, centers=_CENTERS, across=0.3, seed=1, edit=None
):
    """Build three bands. Reflection about the midpoint of the centers fixes the exact phase."""

    rng = np.random.default_rng(seed)
    grid = dft.RealSpaceGrid([size if i == axis else 7 for i in range(3)], _LENGTHS)
    kpoints, points = [], []
    for index, step in enumerate(steps):
        reduced = np.full(3, 0.1)
        reduced[axis] = step / 5
        kpoint = dft.KPoint(reduced, coordinate_system="reduced")
        basis = dft.PlaneWaveBasis.from_reduced_kpoint(grid, _CUTOFF, kpoint.vector)
        signed_g = np.asarray(basis.active_integer_g)
        momentum = reduced + signed_g
        envelope = np.exp(-0.1 * np.sum((2 * pi * momentum / _LENGTHS) ** 2, axis=1))
        states = []
        for center in centers:
            position = np.full(3, across)
            position[axis] = center
            states.append(envelope * np.exp(-2j * pi * momentum @ position))
        # The empty state and the mixing of both occupied states are arbitrary.
        states.append(rng.normal(size=len(envelope)) + 1j * rng.normal(size=len(envelope)))
        orthonormal = np.linalg.qr(np.array(states).T)[0].T
        mixing = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
        orthonormal[:2] = mixing @ orthonormal[:2]
        energies, residuals = np.array(_ENERGIES), np.full(3, 1e-6)
        if edit is not None:
            edit(index, orthonormal, energies, residuals, signed_g)
        eigen = PeriodicEigenResult._from_compact(
            eigenvalues=mx.array(energies, mx.float32),
            compact_coefficients=basis._state_from_compact(mx.array(orthonormal, mx.complex64)),
            basis=basis,
            residuals=mx.array(residuals, mx.float32),
            orthonormality_error=0.0,
            iterations=1,
            converged=True,
            subspace_size=3,
            restart_count=0,
        )
        kpoints.append(kpoint)
        points.append(PeriodicBandPointResult(kpoint, basis, eigen))
    return dft.PeriodicBandStructureResult(
        kpoints=tuple(kpoints),
        eigenvalues=mx.stack([point.eigen.eigenvalues for point in points]),
        residuals=mx.stack([point.eigen.residuals for point in points]),
        points=tuple(points),
        occupied_band_count=2,
        cutoff_hartree=_CUTOFF,
        density_source="scf_result",
        timings={},
    )


@pytest.mark.parametrize(
    ("axis", "steps", "size"),
    [
        # Five grid points cut the basis along the string, so a wrapped G would find a partner.
        (0, (-2, -1, 0, 1, 2), 5),
        (1, (0, 1, 2, -2, -1), 5),
        # The same string in unwrapped coordinates needs room for its shifted basis.
        (2, (0, 1, 2, 3, 4), 9),
    ],
    ids=["closing-wrap", "inner-wrap", "unwrapped"],
)
def test_phase_follows_the_centers_of_the_occupied_orbitals(axis, steps, size):
    bands = _bands(axis, steps, size)
    assert len({point.basis.active_count for point in bands.points}) > 1
    result = dft.occupied_berry_phase(bands, axis=axis)
    assert result.phase_rad == pytest.approx(remainder(2 * pi * sum(_CENTERS), 2 * pi), abs=1e-6)
    assert (result.axis, result.kpoint_count, result.occupied_band_count) == (axis, 5, 2)
    assert 0.1 < result.minimum_link_singular_value < 1.0
    assert result.sampled_indirect_gap_hartree == pytest.approx(0.6, abs=1e-6)

    # Other mixtures of the occupied states and a shift across the string change nothing.
    other = dft.occupied_berry_phase(_bands(axis, steps, size, across=0.45, seed=2), axis=axis)
    assert other.phase_rad == pytest.approx(result.phase_rad, abs=1e-6)
    # A shift along the string counts both bands. This one crosses the branch at pi.
    moved = [center - 0.12 for center in _CENTERS]
    shifted = dft.occupied_berry_phase(_bands(axis, steps, size, centers=moved), axis=axis)
    assert shifted.phase_rad > 0.0 > result.phase_rad
    change = remainder(shifted.phase_rad - result.phase_rad, 2 * pi)
    assert change == pytest.approx(-4 * pi * 0.12, abs=1e-6)


def _unshared_state(index, states, _energies, _residuals, signed_g):
    if index == 4:
        # The closing link needs G + 1, which is outside the grid. An FFT index would wrap.
        edge = np.flatnonzero((signed_g == (2, 0, 0)).all(axis=1))
        states[:2, edge] = [[1.0], [0.0]]
        states[0, np.arange(states.shape[1]) != edge] = 0.0
        states[1] /= np.linalg.norm(states[1])


def _indirect_overlap(index, _states, energies, _residuals, _signed_g):
    if index in (1, 3):
        energies += 0.7 * (index - 2)


def _large_residual(index, _states, _energies, residuals, _signed_g):
    residuals[2] = 0.7 if index == 4 else 1e-6


def _stretched_state(index, states, _energies, _residuals, _signed_g):
    states[0] *= 1.01 if index == 4 else 1.0


@pytest.mark.parametrize(
    ("bands", "axis", "message"),
    [
        (lambda: _bands().to_dict(), 0, "must be the PeriodicBandStructureResult"),
        (_bands, 1, "advance by 1/5 along reciprocal axis 1"),
        (lambda: _bands(steps=(2, 1, 0, -1, -2)), 0, "advance by 1/5"),
        (lambda: _bands(steps=(-2, -1, 0, 1)), 0, "advance by 1/4"),
        (lambda: _bands(steps=(-2, -1, 0, 1, 2, 3)), 0, "repeated endpoint"),
        (lambda: replace(_bands(), occupied_band_count=3), 0, "one empty band"),
        (lambda: _bands(edit=_indirect_overlap), 0, "not separated"),
        (lambda: _bands(edit=_large_residual), 0, "not separated"),
        (lambda: _bands(edit=_stretched_state), 0, "not orthonormal"),
        (lambda: _bands(edit=_unshared_state), 0, "after band k-point 4 nearly lose a direction"),
    ],
)
def test_phase_refuses_an_incomplete_string_or_an_unresolved_occupied_space(bands, axis, message):
    with pytest.raises(ValueError, match=message):
        dft.occupied_berry_phase(bands(), axis=axis)


@pytest.mark.parametrize("name", ["eigenvalues", "residuals"])
def test_phase_refuses_complex_values_before_a_cast_drops_the_imaginary_part(name):
    bands = _bands()
    values = np.asarray(getattr(bands, name)) + 1j
    with pytest.raises(ValueError, match="must be real"):
        dft.occupied_berry_phase(replace(bands, **{name: values}), axis=0)


def test_phase_reserves_memory_before_it_reads_the_string(monkeypatch):
    bands = _bands()

    def deny(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("test budget exhausted")

    monkeypatch.setattr(_admission, "admit", deny)
    # Every scan and cast of the module needs one of these names.
    monkeypatch.setattr(berry_phase, "np", None)
    monkeypatch.setattr(berry_phase, "_link_shift", None)
    with pytest.raises(MemoryError, match="test budget"):
        dft.occupied_berry_phase(bands, axis=0)
