"""Occupied Berry phases of two identical orbitals with known centers on a tiny grid."""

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


def _solve(kpoints, grid_shape, centers, *, widths=(0.1, 0.1), seed=1, edit=None):
    """Build three bands from two orbitals at fractional centers and an arbitrary empty state."""

    rng = np.random.default_rng(seed)
    grid = dft.RealSpaceGrid(grid_shape, _LENGTHS)
    points = []
    for index, reduced in enumerate(kpoints):
        kpoint = dft.KPoint(reduced, coordinate_system="reduced")
        basis = dft.PlaneWaveBasis.from_reduced_kpoint(grid, _CUTOFF, kpoint.vector)
        signed_g = np.asarray(basis.active_integer_g)
        momentum = np.asarray(reduced) + signed_g
        kinetic = np.sum((2 * pi * momentum / _LENGTHS) ** 2, axis=1)
        states = [
            np.exp(-width * kinetic - 2j * pi * momentum @ np.asarray(center))
            for center, width in zip(centers, widths, strict=True)
        ]
        states.append(rng.normal(size=len(signed_g)) + 1j * rng.normal(size=len(signed_g)))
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
        points.append(PeriodicBandPointResult(kpoint, basis, eigen))
    return dft.PeriodicBandStructureResult(
        kpoints=tuple(point.requested_kpoint for point in points),
        eigenvalues=mx.stack([point.eigen.eigenvalues for point in points]),
        residuals=mx.stack([point.eigen.residuals for point in points]),
        points=tuple(points),
        occupied_band_count=2,
        cutoff_hartree=_CUTOFF,
        density_source="scf_result",
        timings={},
    )


def _bands(
    axis=0, steps=(-2, -1, 0, 1, 2), size=5, *, centers=_CENTERS, across=0.3, seed=1, edit=None
):
    """Build one string. Reflection about the midpoint of the centers fixes the exact phase."""

    def place(value, elsewhere):
        return [value if i == axis else elsewhere for i in range(3)]

    kpoints = [place(step / 5, 0.1) for step in steps]
    orbitals = [place(center, across) for center in centers]
    return _solve(kpoints, place(size, 7), orbitals, seed=seed, edit=edit)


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
    monkeypatch.setattr(berry_phase, "_link_offset", None)
    with pytest.raises(MemoryError, match="test budget"):
        dft.occupied_berry_phase(bands, axis=0)


_MESH = (3, 2, 2)
_MESH_POINTS = [
    ((i + 0.2) / 3, (j + 0.2) / 2, (k + 0.2) / 2)
    for i in range(3)
    for j in range(2)
    for k in range(2)
]
_ORBITALS = np.array([(0.10, 0.20, 0.30), (0.395, 0.45, 0.15)])


def _mesh_bands(centers=_ORBITALS, points=_MESH_POINTS, **options):
    return _solve(points, (9, 9, 9), centers, **options)


def _change(initial, final, *, mesh_shape=_MESH, max_phase_step_rad=0.6):
    return dft.occupied_berry_phase_change(
        initial, final, mesh_shape=mesh_shape, max_phase_step_rad=max_phase_step_rad
    )


def _strings(bands, axis):
    """Return one string of the mesh after another as a separate band result."""

    order = np.moveaxis(np.arange(12).reshape(_MESH), axis, -1).reshape(-1, _MESH[axis])
    for string in order:
        rows = mx.array(string)
        yield replace(
            bands,
            kpoints=tuple(bands.kpoints[i] for i in string),
            points=tuple(bands.points[i] for i in string),
            eigenvalues=bands.eigenvalues[rows],
            residuals=bands.residuals[rows],
        )


def test_change_follows_a_rigid_shift_across_the_branch_in_any_point_order():
    shift = np.array([0.02, -0.01, 0.015])
    initial = _mesh_bands()
    # The other result lists its points backward, and half of them one reciprocal vector lower.
    points = [np.subtract(k, (i % 2, 0, 0)) for i, k in enumerate(_MESH_POINTS)][::-1]
    final = _mesh_bands(_ORBITALS + shift, points, seed=2)
    result = _change(initial, final)
    assert result.mean_phase_change_rad == pytest.approx(4 * pi * shift, abs=1e-6)
    assert result.largest_phase_step_rad == pytest.approx(4 * pi * 0.02, abs=1e-6)
    assert (result.mesh_shape, result.occupied_band_count) == (_MESH, 2)
    assert result.sampled_indirect_gap_hartree == pytest.approx(0.6, abs=1e-6)
    ends = [
        [dft.occupied_berry_phase(string, axis=0) for string in _strings(bands, 0)]
        for bands in (initial, _mesh_bands(_ORBITALS + shift))
    ]
    assert all(old.phase_rad > 3.0 and new.phase_rad < -2.9 for old, new in zip(*ends, strict=True))

    back = _change(final, initial)
    assert back.mean_phase_change_rad == pytest.approx(-4 * pi * shift, abs=1e-6)
    assert back.minimum_link_singular_value == pytest.approx(
        result.minimum_link_singular_value, abs=1e-6
    )


def test_change_averages_the_differences_of_matching_strings():
    # Unlike orbitals this close mix differently at every k-point, so the strings disagree.
    orbitals, widths = np.array([(0.10, 0.20, 0.30), (0.25, 0.30, 0.22)]), (0.1, 0.3)
    initial = _mesh_bands(orbitals, widths=widths)
    final = _mesh_bands(orbitals + [[0.0, 0.0, 0.0], [0.03, -0.02, 0.04]], widths=widths)
    result = _change(initial, final)
    steps, links = [], []
    for axis in range(3):
        pairs = [
            [dft.occupied_berry_phase(string, axis=axis) for string in _strings(bands, axis)]
            for bands in (initial, final)
        ]
        steps.append(
            [
                remainder(new.phase_rad - old.phase_rad, 2 * pi)
                for old, new in zip(*pairs, strict=True)
            ]
        )
        links += [end.minimum_link_singular_value for ends in pairs for end in ends]
    assert max(max(axis) - min(axis) for axis in steps) > 1e-3
    assert result.mean_phase_change_rad == pytest.approx([np.mean(x) for x in steps], abs=1e-12)
    assert result.largest_phase_step_rad == pytest.approx(
        max(abs(step) for axis in steps for step in axis), abs=1e-12
    )
    assert result.minimum_link_singular_value == min(links)


def _gap_across_strings(index, _states, energies, _residuals, _signed_g):
    # Points 0 and 11 share no string, so every single string keeps its gap.
    energies += {0: 0.35, 11: -0.35}.get(index, 0.0)


@pytest.mark.parametrize(
    ("final", "options", "message"),
    [
        (lambda: _mesh_bands(points=_MESH_POINTS[:-1]), {}, "has 12 k-points"),
        (lambda: _mesh_bands(points=[*_MESH_POINTS[:-1], _MESH_POINTS[0]]), {}, "0 and 11 share"),
        (
            lambda: _mesh_bands(points=np.add(_MESH_POINTS, 0.01)),
            {},
            "final bands: band k-point 0 is not on the uniform mesh",
        ),
        (lambda: _mesh_bands(edit=_gap_across_strings), {}, "final bands: .* not separated"),
        (lambda: _mesh_bands(_ORBITALS + 0.02), {"max_phase_step_rad": 0.2}, "more than max_phase"),
        (_mesh_bands, {"max_phase_step_rad": pi}, "between 0 and pi"),
        (_mesh_bands, {"max_phase_step_rad": float("nan")}, "between 0 and pi"),
        (_mesh_bands, {"mesh_shape": (12, 1, 1)}, "at least 2"),
        (_mesh_bands, {"mesh_shape": (2, 3, 2)}, "initial bands: band k-point 2 is not on"),
    ],
)
def test_change_refuses_band_sets_that_do_not_match(final, options, message):
    with pytest.raises(ValueError, match=message):
        _change(_mesh_bands(), final(), **options)


def test_change_makes_one_request_before_it_reads_either_mesh(monkeypatch):
    initial, final = _mesh_bands(), _mesh_bands(_ORBITALS + 0.01)
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    _change(initial, final)
    assert len(requests) == 1

    def deny(*, additional_bytes):
        raise MemoryError("test budget exhausted")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(berry_phase, "np", None)
    with pytest.raises(MemoryError, match="test budget"):
        _change(initial, final)
