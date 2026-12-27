"""Hole and particle centers of single excitations against known positions and densities."""

from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    TransitionCharacter,
    build_ri_integrals,
    compute_dipole_integrals,
    compute_overlap,
    load_basis,
    measure_transition_character,
    run_rhf,
    run_ri_cis,
)
from mlx_atomistic.qc import transition_character as module

# Two occupied and three virtual orbitals, each at one place.
_PLACES = np.array(
    [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [5.0, 3.0, 0.0], [9.0, -1.0, 0.0], [70.0, 80.0, 90.0]]
)


def _model(weights=(0.75, 0.25), *, seed: int = 4) -> dict[str, np.ndarray]:
    """Return an excitation from orbital 0 to 2 and 1 to 3 in overlapping basis functions."""

    basis = np.eye(5) + np.random.default_rng(seed).uniform(-0.3, 0.3, (5, 5))
    orbitals = np.linalg.inv(basis)
    return {
        # The pairs have opposite signs, which do not affect any density.
        "amplitudes": np.array(
            [[math.sqrt(weights[0]), 0.0, 0.0], [0.0, -math.sqrt(weights[1]), 0.0]]
        ),
        "c_occ": orbitals[:, :2],
        "c_vir": orbitals[:, 2:],
        "ao_overlap": basis.T @ basis,
        "dipole_ao": np.stack([basis.T @ np.diag(axis) @ basis for axis in _PLACES.T]),
    }


def _density_centers(inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return both centers from explicit AO densities."""

    x, c_occ, c_vir = inputs["amplitudes"], inputs["c_occ"], inputs["c_vir"]
    hole = np.einsum("mi,ia,ja,nj->mn", c_occ, x, x, c_occ)
    particle = np.einsum("ma,ia,ib,nb->mn", c_vir, x, x, c_vir)
    return tuple(np.einsum("mn,dmn->d", d, inputs["dipole_ao"]) for d in (hole, particle))


def _measure(inputs: dict[str, np.ndarray], **changes: np.ndarray) -> TransitionCharacter:
    inputs = {**inputs, **changes}
    return measure_transition_character(inputs.pop("amplitudes"), **inputs)


@pytest.mark.parametrize(
    ("weights", "effective_pairs", "hole", "particle"),
    [
        pytest.param((0.75, 0.25), 1.6, [0.5, 0.0, 1.0], [6.0, 2.0, 0.0], id="unequal"),
        pytest.param((0.5, 0.5), 2.0, [1.0, 0.0, 1.0], [7.0, 1.0, 0.0], id="degenerate"),
        pytest.param((1.0, 0.0), 1.0, [0.0, 0.0, 1.0], [5.0, 3.0, 0.0], id="one-pair"),
    ],
)
def test_centers_are_weighted_averages_over_all_pairs(weights, effective_pairs, hole, particle):
    inputs = _model(weights)
    result = _measure(inputs)
    np.testing.assert_allclose(result.pair_weights, weights, atol=1e-14)
    assert result.effective_pairs == pytest.approx(effective_pairs, rel=1e-13)
    np.testing.assert_allclose(result.hole_center_bohr, hole, atol=1e-12)
    np.testing.assert_allclose(result.particle_center_bohr, particle, atol=1e-12)
    displacement = np.subtract(particle, hole)
    np.testing.assert_allclose(result.displacement_bohr, displacement, atol=1e-12)
    assert result.distance_bohr == pytest.approx(np.linalg.norm(displacement), rel=1e-13)
    hole_density, particle_density = _density_centers(inputs)
    np.testing.assert_allclose(result.hole_center_bohr, hole_density, atol=1e-12)
    np.testing.assert_allclose(result.particle_center_bohr, particle_density, atol=1e-12)


@pytest.mark.parametrize("weights", [(0.75, 0.25), (0.5, 0.5)])
def test_result_does_not_depend_on_the_choice_of_orbitals(weights):
    inputs = _model(weights)
    expected = _measure(inputs)
    rng = np.random.default_rng(8)
    occ, vir = (np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (2, 3))
    rotated = {
        "amplitudes": occ.T @ inputs["amplitudes"] @ vir,
        "c_occ": inputs["c_occ"] @ occ,
        "c_vir": inputs["c_vir"] @ vir,
    }
    flipped = {"amplitudes": -inputs["amplitudes"]}
    for changes in (rotated, flipped):
        result = _measure(inputs, **changes)
        np.testing.assert_allclose(result.pair_weights, expected.pair_weights, atol=1e-13)
        np.testing.assert_allclose(result.hole_center_bohr, expected.hole_center_bohr, atol=1e-11)
        np.testing.assert_allclose(
            result.particle_center_bohr, expected.particle_center_bohr, atol=1e-11
        )
    # Orbitals that were rotated without their amplitudes describe another state.
    mixed = _measure(inputs, c_vir=rotated["c_vir"])
    assert abs(mixed.distance_bohr - expected.distance_bohr) > 1.0


def test_origin_moves_both_centers_and_not_their_displacement():
    inputs = _model()
    origin = np.array([3.0, -7.0, 11.0])
    moved = inputs["dipole_ao"] - origin[:, None, None] * inputs["ao_overlap"]
    before, after = _measure(inputs), _measure(inputs, dipole_ao=moved)
    np.testing.assert_allclose(after.hole_center_bohr, before.hole_center_bohr - origin, atol=1e-12)
    np.testing.assert_allclose(after.displacement_bohr, before.displacement_bohr, atol=1e-12)


def test_result_is_read_only_and_inputs_stay_as_they_are():
    inputs = _model()
    copies = {name: array.copy() for name, array in inputs.items()}
    result = _measure(inputs)
    for name, array in inputs.items():
        np.testing.assert_array_equal(array, copies[name])
        assert array.flags.writeable
    for name in ("pair_weights", "hole_center_bohr", "particle_center_bohr", "displacement_bohr"):
        assert not getattr(result, name).flags.writeable
    # Amplitudes and orbitals in single precision are close enough to normalized.
    single = {name: inputs[name].astype(np.float32) for name in ("amplitudes", "c_occ", "c_vir")}
    np.testing.assert_allclose(
        _measure(inputs, **single).displacement_bohr, result.displacement_bohr, atol=1e-5
    )


def _changed(name: str, change) -> dict[str, np.ndarray]:
    return {name: change(_model()[name])}


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        pytest.param(_changed("amplitudes", lambda x: 0.0 * x), ValueError, "add up to 1", id="0"),
        pytest.param(
            _changed("amplitudes", lambda x: 0.9999 * x), ValueError, "got 0.9998", id="scaled"
        ),
        pytest.param(
            {
                **_changed("amplitudes", lambda x: x[:, :1]),
                **_changed("c_vir", lambda c: c[:, :1]),
            },
            ValueError,
            "got 0.75",
            id="projection-loss",
        ),
        pytest.param(
            _changed("amplitudes", lambda x: x[None]), ValueError, "one root", id="all-roots"
        ),
        pytest.param(
            _changed("amplitudes", lambda x: x[:1]), ValueError, "c_occ must have", id="frozen"
        ),
        pytest.param(
            _changed("dipole_ao", lambda r: r[0]), ValueError, "dipole_ao must have", id="one-axis"
        ),
        pytest.param(
            _changed("ao_overlap", lambda s: s[:4]), ValueError, "ao_overlap must", id="overlap"
        ),
        pytest.param(
            _changed("amplitudes", lambda x: x + 0.0j), TypeError, "real numbers", id="complex"
        ),
        pytest.param(_changed("c_occ", lambda c: c.tolist()), TypeError, "NumPy array", id="list"),
        pytest.param(
            _changed("c_occ", lambda c: np.where(c == c[0, 0], np.nan, c)),
            ValueError,
            "c_occ must contain only finite",
            id="nan",
        ),
        pytest.param(
            _changed("dipole_ao", lambda r: np.where(r == r[2, 0, 0], np.inf, r)),
            ValueError,
            "dipole_ao must contain only finite",
            id="infinite-position",
        ),
        pytest.param(
            _changed("ao_overlap", lambda s: np.eye(5)), ValueError, "orthonormal", id="metric"
        ),
        pytest.param(
            _changed("c_vir", lambda c: 1.001 * c),
            ValueError,
            "0.002 .virtual",
            id="scaled-orbital",
        ),
        pytest.param({"c_vir": np.eye(5)[:, 2:]}, ValueError, "orthonormal", id="other-basis"),
        # Momentum integrals change sign when transposed and would give a center of zero.
        pytest.param(
            _changed("dipole_ao", lambda r: np.triu(r, 1) - np.triu(r, 1).transpose(0, 2, 1)),
            ValueError,
            "dipole_ao must be symmetric",
            id="momentum",
        ),
    ],
)
def test_inputs_that_do_not_fit_are_refused(changes, error, message):
    with pytest.raises(error, match=message):
        _measure(_model(), **changes)


def test_occupied_orbital_among_the_virtual_ones_is_refused():
    inputs = _model()
    mixed = inputs["c_vir"].copy()
    mixed[:, 2] = inputs["c_occ"][:, 0]
    with pytest.raises(ValueError, match=r"1 \(between them\)"):
        _measure(inputs, c_vir=mixed)


def test_refused_memory_request_comes_before_any_calculation(monkeypatch):
    requests = []

    def refuse(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)
        raise MemoryError("refused")

    def fail(*args, **kwargs):
        raise AssertionError("calculated before the memory request")

    monkeypatch.setattr(_admission, "admit", refuse)
    monkeypatch.setattr(module, "_as_float64", fail)
    inputs = _model()
    single = {name: array.astype(np.float32) for name, array in inputs.items()}
    for case in (inputs, single):
        with pytest.raises(MemoryError, match="refused"):
            _measure(case)
    # Copies in float64 of all inputs but two of the three position matrices.
    assert requests[1] - requests[0] == 8 * (6 + 10 + 15 + 25 + 25)


@pytest.mark.parametrize(("n_occ", "n_vir"), [(16, 104), (60, 60), (2, 6)])
def test_memory_request_covers_the_measured_peak(monkeypatch, n_occ, n_vir):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    rng = np.random.default_rng(2)
    n_ao = 120
    orbitals = np.linalg.qr(rng.normal(size=(n_ao, n_ao)))[0]
    x = rng.normal(size=(n_occ, n_vir))
    inputs = {
        "amplitudes": x / np.linalg.norm(x),
        "c_occ": orbitals[:, :n_occ],
        "c_vir": orbitals[:, n_occ : n_occ + n_vir],
        "ao_overlap": np.eye(n_ao),
        "dipole_ao": np.stack([np.diag(rng.normal(size=n_ao)) for _ in range(3)]),
    }
    _measure(inputs)
    tracemalloc.start()
    _measure(inputs)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < requests[-1] < 4 * peak + 100_000


def test_excitations_of_water_with_a_frozen_orbital():
    # The symmetry axis of the molecule is z, so every state is centered on it.
    water = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]],
        unit="angstrom",
    )
    basis = load_basis(water, "sto-3g")
    integrals = build_ri_integrals(water, basis)
    rhf = run_rhf(integrals)
    n_frozen = 1
    states = run_ri_cis(rhf, integrals, n_roots=3, n_frozen=n_frozen)
    c = rhf.mo_coefficients
    inputs = {
        "c_occ": c[:, n_frozen : rhf.n_occ],
        "c_vir": c[:, rhf.n_occ :],
        "ao_overlap": compute_overlap(basis),
        "dipole_ao": compute_dipole_integrals(basis),
    }
    distances = []
    for x in states.amplitudes:
        result = measure_transition_character(x, **inputs)
        hole, particle = _density_centers({"amplitudes": x, **inputs})
        np.testing.assert_allclose(result.hole_center_bohr, hole, atol=1e-10)
        np.testing.assert_allclose(result.particle_center_bohr, particle, atol=1e-10)
        np.testing.assert_allclose(result.displacement_bohr[:2], 0.0, atol=1e-8)
        assert np.sum(result.pair_weights) == pytest.approx(1.0, abs=1e-12)
        distances.append(result.distance_bohr)
    # The virtual orbitals of water lie toward its hydrogen atoms.
    assert min(distances) > 0.1
    with pytest.raises(ValueError, match="c_occ must have shape"):
        measure_transition_character(states.amplitudes[0], **{**inputs, "c_occ": c[:, : rhf.n_occ]})
