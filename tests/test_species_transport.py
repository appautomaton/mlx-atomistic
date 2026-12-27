"""Charge displacement and conductivity split by species, against explicit sums over pairs."""

from __future__ import annotations

import itertools
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic import _species_transport as module
from mlx_atomistic.core import Cell
from mlx_atomistic.displacement import (
    CollectiveChargeDisplacement,
    SpeciesChargeDisplacement,
    collective_charge_mean_squared_displacement,
    fit_collective_conductivity_window,
)

_SKEWED = np.array([[10.0, 0.0, 0.0], [4.0, 9.0, 0.0], [-2.0, 3.0, 8.0]])
# Sites 5 and 0 of species 7, sites 3, 1 and 4 of species -3. Site 2 belongs to the host only.
_PARTICLES = [5, 3, 0, 1, 4]
_CHARGES = np.array([1.0, -0.5, 2.0, -1.5, 0.25])
_SPECIES = [7, -3, 7, -3, -3]
_LAGS = [3, 0, 1, 5]


def _walk(n_frames: int = 12, n_sites: int = 6, seed: int = 3) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(scale=0.4, size=(n_frames, n_sites, 3))
    return 2.0 + np.cumsum(steps + [0.1, -0.05, 0.02], axis=0)


def _pair_sums(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return both parts from a plain sum over every pair of sites, origin and lag."""

    axes = [sorted(set(_SPECIES)).index(label) for label in _SPECIES]
    products, own = np.zeros((len(_LAGS), 2, 2)), np.zeros((len(_LAGS), 2))
    for row, lag in enumerate(_LAGS):
        origins = len(positions) - lag
        for start in range(origins):
            moved = positions[start + lag] - positions[start]
            for i, a in enumerate(axes):
                own[row, a] += _CHARGES[i] ** 2 * (moved[i] @ moved[i]) / origins
                for j, b in enumerate(axes):
                    products[row, a, b] += (
                        _CHARGES[i] * _CHARGES[j] * (moved[i] @ moved[j]) / origins
                    )
    return products, own


@pytest.mark.parametrize("as_mlx", [False, True], ids=["numpy", "mlx"])
@pytest.mark.parametrize(
    ("reference", "weights", "correction"),
    [
        pytest.param(None, None, "none", id="no-reference"),
        pytest.param([2, 0], None, "mean of 2 particles", id="mean"),
        pytest.param([2, 0], [3.0, 1.0], "weighted mean of 2 particles", id="weighted-mean"),
    ],
)
def test_parts_equal_the_sum_over_all_pairs(as_mlx, reference, weights, correction):
    positions = _walk()
    relative = positions[:, _PARTICLES]
    if reference is not None:
        shares = np.array(weights or [1.0, 1.0]) / sum(weights or [1.0, 1.0])
        relative = relative - np.einsum("r,trk->tk", shares, positions[:, reference])[:, None]
    fractional = positions @ np.linalg.inv(_SKEWED)
    wrapped = (fractional - np.floor(fractional)) @ _SKEWED

    def frames() -> Iterator[mx.array | np.ndarray]:
        buffer = np.empty((6, 3), dtype=np.float32 if as_mlx else np.float64)
        for frame in wrapped:
            buffer[:] = frame
            yield mx.array(buffer) if as_mlx else buffer

    options = {
        "charges": _CHARGES,
        "frame_interval": 0.5,
        "lags": _LAGS,
        "cell": Cell(_SKEWED),
        "particles": _PARTICLES,
        "drift_reference": reference,
        "drift_reference_weights": weights,
    }
    result = collective_charge_mean_squared_displacement(frames(), species=_SPECIES, **options)
    parts = result.species
    np.testing.assert_array_equal(parts.labels, [-3, 7])
    np.testing.assert_array_equal(parts.site_counts, [3, 2])
    np.testing.assert_allclose(parts.net_charges, [-1.75, 3.0], rtol=1e-15)
    assert result.drift_correction == correction
    assert parts.drift_correction == correction
    products, own = _pair_sums(relative)
    tolerance = 1e-4 if as_mlx else 1e-10
    np.testing.assert_allclose(parts.moment_products, products, atol=tolerance)
    np.testing.assert_allclose(parts.self_mean_squared, own, atol=tolerance)
    # The parts add up, and each matrix is a mean of squares in any direction.
    np.testing.assert_allclose(
        parts.moment_products.sum(axis=(1, 2)), result.total_mean_squared, rtol=1e-12
    )
    np.testing.assert_allclose(
        parts.self_mean_squared.sum(axis=1), result.self_mean_squared, rtol=1e-12
    )
    np.testing.assert_array_equal(parts.moment_products, parts.moment_products.transpose(0, 2, 1))
    assert np.linalg.eigvalsh(parts.moment_products).min() > -1e-12
    assert not parts.moment_products[1].any()
    assert not parts.self_mean_squared[1].any()
    for name in ("labels", "site_counts", "net_charges", "moment_products", "self_mean_squared"):
        assert not getattr(parts, name).flags.writeable

    # Species change nothing in the total.
    plain = collective_charge_mean_squared_displacement(frames(), **options)
    assert plain.species is None
    for name in ("total_mean_squared", "self_mean_squared", "cross_mean_squared", "lag_times"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(result, name))


@pytest.mark.parametrize("direction", [1.0, -1.0], ids=["together", "opposite"])
def test_unlike_term_has_the_sign_of_the_current_and_counts_twice(direction):
    # Two cations and one doubly charged anion. Their self terms do not depend on the direction.
    velocities = np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0 * direction, 0.0, 0.0]])
    result = collective_charge_mean_squared_displacement(
        [velocities * time for time in range(6)],
        charges=[1.0, 1.0, -2.0],
        frame_interval=1.0,
        lags=[1, 2],
        cell=None,
        species=[1, 1, 2],
    )
    cations, anions = 4.0, -6.0 * direction
    for row, time in enumerate((1.0, 2.0)):
        expected = [[cations**2, cations * anions], [cations * anions, anions**2]]
        np.testing.assert_allclose(
            result.species.moment_products[row], np.multiply(expected, time**2), rtol=1e-14
        )
        np.testing.assert_allclose(
            result.species.self_mean_squared[row], [8.0 * time**2, 36.0 * time**2], rtol=1e-14
        )
        # Like cations contribute 8, the anion has no partner, and the pair counts twice.
        assert result.cross_mean_squared[row] == pytest.approx(
            (8.0 + 2.0 * cations * anions) * time**2, rel=1e-13
        )


def test_order_of_the_sites_does_not_matter():
    frames = list(_walk())
    order = np.array([3, 0, 4, 2, 1])
    results = [
        collective_charge_mean_squared_displacement(
            frames,
            charges=_CHARGES[chosen],
            frame_interval=1.0,
            lags=_LAGS,
            cell=None,
            particles=np.array(_PARTICLES)[chosen],
            species=np.array(_SPECIES, dtype=np.int16)[chosen],
        ).species
        for chosen in (np.arange(5), order)
    ]
    np.testing.assert_array_equal(results[0].labels, results[1].labels)
    np.testing.assert_allclose(results[0].moment_products, results[1].moment_products, rtol=1e-12)
    np.testing.assert_allclose(
        results[0].self_mean_squared, results[1].self_mean_squared, rtol=1e-12
    )


@pytest.mark.parametrize(
    ("species", "error", "message"),
    [
        ([1, 2], ValueError, r"each of the 3 selected particles, got shape \(2,\)"),
        (np.ones((3, 1), dtype=int), ValueError, r"got shape \(3, 1\)"),
        ([1, 2, 2.0], TypeError, "integers"),
        ([1, True, 2], TypeError, "integers"),
        (np.array([True, False, True]), TypeError, "integers"),
        (["Li", "F", "F"], TypeError, "integers"),
        ("123", TypeError, "sequence or array"),
        (3, TypeError, "sequence or array"),
        (np.array([0, 1, 2**63], dtype=np.uint64), ValueError, "int64"),
    ],
)
def test_unsuitable_labels_are_refused(species, error, message):
    with pytest.raises(error, match=message):
        collective_charge_mean_squared_displacement(
            [np.zeros((3, 3))] * 2,
            charges=[1.0, 1.0, -2.0],
            frame_interval=1.0,
            lags=[1],
            cell=None,
            species=species,
        )


def _record_requests(monkeypatch, *, refuse: bool = False) -> list[int]:
    requests: list[int] = []

    def admit(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)
        if refuse:
            raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", admit)
    return requests


def test_memory_request_counts_the_species_and_comes_first(monkeypatch):
    requests = _record_requests(monkeypatch, refuse=True)

    def fail(*args, **kwargs):
        raise AssertionError("allocated before the memory request")

    monkeypatch.setattr(module.SpeciesSums, "__init__", fail)

    def request(n_species: int, n_lags: int) -> int:
        requests.clear()
        with pytest.raises(MemoryError, match="refused"):
            collective_charge_mean_squared_displacement(
                [np.zeros((40, 3))] * 2,
                charges=np.ones(40),
                frame_interval=1.0,
                lags=range(n_lags),
                cell=None,
                species=np.arange(40) % n_species,
            )
        assert len(requests) == 1
        return requests[0]

    # Each lag holds one matrix and one row in float64.
    for n_lags in (10, 20):
        grown = request(40, n_lags) - request(1, n_lags)
        assert 8 * n_lags * (40 * 41 - 2) < grown < 12 * n_lags * 40 * 41 + 20_000
    # Many labels are staged under a request of their own.
    monkeypatch.setattr(module, "_MAX_UNREQUESTED_SITES", 39)
    assert request(1, 1) == 56 * 40


def test_memory_request_covers_the_measured_peak(monkeypatch):
    requests = _record_requests(monkeypatch)
    frames = list(np.random.default_rng(1).normal(size=(12, 200, 3)))

    def run() -> CollectiveChargeDisplacement:
        return collective_charge_mean_squared_displacement(
            frames,
            charges=np.ones(200),
            frame_interval=1.0,
            lags=range(1, 11),
            cell=None,
            species=np.arange(200) % 40,
        )

    result = run()
    replicas = [result, result, result]

    def fit() -> object:
        return fit_collective_conductivity_window(
            replicas,
            time_window=(1.0, 10.0),
            volume_angstrom3=1e3,
            temperature_k=300.0,
            reference_frame="laboratory",
        )

    fit()
    for work in (run, fit):
        requests.clear()
        tracemalloc.start()
        work()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert len(requests) == 1
        assert peak < requests[0]
    assert requests[0] < 20 * peak


# Conductivity in S/m of a slope of 1 e^2 A^2/ps at 1000 A^3 and 300 K, from SI definitions.
_SCALE = (1.602176634e-19**2 * 1e-20 / 1e-12) / (6.0 * 1000.0 * 1e-30 * 1.380649e-23 * 300.0)
_WINDOW = {"time_window": (1.0, 6.0), "volume_angstrom3": 1000.0, "temperature_k": 300.0}
_TIMES = np.arange(8.0)


def _replica(
    shift: float, order: np.ndarray | None = None, **changes
) -> CollectiveChargeDisplacement:
    """Return lines with known slopes and intercepts for one cation and two anion species.

    ``shift`` moves the unlike term and the first diagonal term in opposite directions, so that
    the total does not notice it.
    """

    slopes = np.array([[5.0 - 2.0 * shift, 0.7 + shift], [0.7 + shift, 3.0]])
    offsets = np.array([[0.4, -0.1], [-0.1, 0.3]])
    times = _TIMES if order is None else _TIMES[order]
    products = offsets + slopes * times[:, None, None]
    own = np.array([0.2, 0.1]) + np.array([4.0, 3.5]) * times[:, None]
    parts = {
        "labels": np.array([3, 11]),
        "site_counts": np.array([35, 70]),
        "net_charges": np.array([35.0, -35.0]),
        "moment_products": products,
        "self_mean_squared": own,
        **changes,
    }
    total, own_total = products.sum(axis=(1, 2)), own.sum(axis=1)
    return CollectiveChargeDisplacement(
        lag_times=times,
        origin_counts=np.arange(8, 0, -1),
        total_mean_squared=total,
        self_mean_squared=own_total,
        cross_mean_squared=total - own_total,
        net_charge=0.0,
        largest_step=0.1,
        species=SpeciesChargeDisplacement(**parts),
    )


def test_fit_splits_the_conductivity_and_keeps_correlated_errors_together():
    order = np.array([4, 2, 7, 0, 1, 6, 3, 5])
    replicas = [_replica(-0.3), _replica(0.1, order), _replica(0.5)]
    fit = fit_collective_conductivity_window(replicas, reference_frame="mass center", **_WINDOW)
    parts = fit.species
    np.testing.assert_array_equal(parts.labels, [3, 11])
    np.testing.assert_array_equal(parts.site_counts, [35, 70])
    np.testing.assert_array_equal(parts.net_charges, [35.0, -35.0])
    shifts = np.array([-0.3, 0.1, 0.5])
    np.testing.assert_allclose(
        parts.total_conductivities[:, 0, 0], (5.0 - 2.0 * shifts) * _SCALE, rtol=1e-12
    )
    for a, b in ((0, 1), (1, 0)):
        np.testing.assert_allclose(
            parts.total_conductivities[:, a, b], (0.7 + shifts) * _SCALE, rtol=1e-12
        )
    np.testing.assert_allclose(
        parts.self_conductivities, np.tile([4.0, 3.5], (3, 1)) * _SCALE, rtol=1e-12
    )
    # The second species has a negative correlation between different sites.
    np.testing.assert_allclose(parts.distinct_conductivities[:, 1, 1], -0.5 * _SCALE, rtol=1e-11)
    np.testing.assert_allclose(
        parts.distinct_conductivities[:, 0, 0], (1.0 - 2.0 * shifts) * _SCALE, atol=1e-10
    )
    np.testing.assert_allclose(
        parts.total_intercepts, np.tile([[0.4, -0.1], [-0.1, 0.3]], (3, 1, 1)), atol=1e-12
    )
    np.testing.assert_allclose(parts.self_intercepts, np.tile([0.2, 0.1], (3, 1)), atol=1e-12)

    # Both decompositions reproduce the aggregate fit of every replica.
    np.testing.assert_allclose(
        parts.total_conductivities.sum(axis=(1, 2)), fit.apparent_conductivities, rtol=1e-12
    )
    np.testing.assert_allclose(
        parts.distinct_conductivities.sum(axis=(1, 2)), fit.distinct_conductivities, rtol=1e-11
    )
    # Errors of the elements cancel in the total, which their squares would not show.
    unlike = np.std(shifts, ddof=1) / np.sqrt(3.0) * _SCALE
    assert parts.total_standard_errors[0, 1] == pytest.approx(unlike, rel=1e-10)
    assert parts.total_standard_errors[0, 0] == pytest.approx(2.0 * unlike, rel=1e-10)
    assert parts.distinct_standard_errors[0, 0] == pytest.approx(2.0 * unlike, rel=1e-10)
    assert fit.standard_error < 1e-10 * unlike
    np.testing.assert_allclose(parts.self_standard_errors, 0.0, atol=1e-12 * _SCALE)
    np.testing.assert_allclose(
        parts.mean_distinct_conductivities, parts.distinct_conductivities.mean(axis=0), rtol=1e-14
    )
    assert not parts.total_conductivities.flags.writeable

    # The aggregate does not depend on whether the replicas are split.
    plain = fit_collective_conductivity_window(
        [replace(replica, species=None) for replica in replicas], **_WINDOW
    )
    assert plain.species is None
    np.testing.assert_array_equal(plain.apparent_conductivities, fit.apparent_conductivities)

    single = fit_collective_conductivity_window(
        replicas[:1], reference_frame="mass center", **_WINDOW
    ).species
    assert single.total_standard_errors is None
    assert single.self_standard_errors is None
    assert single.distinct_standard_errors is None


@pytest.mark.parametrize(
    ("weighting", "power"), [("uniform", 0.0), ("inverse_time", 1.0)], ids=["uniform", "1/t"]
)
def test_every_part_of_a_fit_has_the_same_weights(weighting, power):
    lags = np.array([5, 1, 9, 2, 7, 3])
    records = [
        collective_charge_mean_squared_displacement(
            _walk(seed=seed),
            charges=_CHARGES,
            particles=_PARTICLES,
            species=_SPECIES,
            frame_interval=0.5,
            lags=lags,
            cell=None,
        )
        for seed in (3, 4)
    ]
    options = {
        "time_window": (0.5, 4.5),
        "volume_angstrom3": 1000.0,
        "temperature_k": 300.0,
        "reference_frame": "host",
    }
    fit = fit_collective_conductivity_window(records, weighting=weighting, **options)
    assert fit.weighting == weighting
    times = np.sort(0.5 * lags)
    order = np.argsort(lags)

    def line(curve: np.ndarray, points: slice = slice(None)) -> np.ndarray:
        """Return the intercept, and the slope in S/m, with rows times ``t**(-power / 2)``."""

        root = times[points] ** (-0.5 * power)
        rows = np.column_stack([root, root * times[points]])
        solution = np.linalg.lstsq(rows, root * curve[order][points], rcond=None)[0]
        return solution * [1.0, _SCALE]

    parts = fit.species
    for idx, record in enumerate(records):
        for curve, slopes, intercepts in (
            (record.total_mean_squared, fit.apparent_conductivities, fit.total_intercepts),
            (record.self_mean_squared, fit.self_conductivities, fit.self_intercepts),
            (record.cross_mean_squared, fit.distinct_conductivities, fit.distinct_intercepts),
        ):
            np.testing.assert_allclose([intercepts[idx], slopes[idx]], line(curve), rtol=1e-10)
        total = record.total_mean_squared
        assert fit.early_apparent_conductivities[idx] == pytest.approx(line(total, slice(0, 3))[1])
        assert fit.late_apparent_conductivities[idx] == pytest.approx(line(total, slice(3, 6))[1])
        for a, b in itertools.product(range(2), repeat=2):
            np.testing.assert_allclose(
                [parts.total_intercepts[idx, a, b], parts.total_conductivities[idx, a, b]],
                line(record.species.moment_products[:, a, b]),
                rtol=1e-10,
            )
    # The parts still add up to the aggregate, with the sign of the unlike term.
    np.testing.assert_allclose(
        fit.self_conductivities + fit.distinct_conductivities,
        fit.apparent_conductivities,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        parts.total_conductivities.sum(axis=(1, 2)), fit.apparent_conductivities, rtol=1e-11
    )
    np.testing.assert_allclose(
        parts.self_conductivities.sum(axis=1), fit.self_conductivities, rtol=1e-11
    )
    default = fit_collective_conductivity_window(records, **options)
    assert default.weighting == "uniform"
    same = np.array_equal(default.apparent_conductivities, fit.apparent_conductivities)
    assert same == (weighting == "uniform")


def test_weights_of_a_fit_are_checked_and_requested_once(monkeypatch):
    replica = _replica(0.1)
    for weighting, error in (("inverse", ValueError), (2.0, TypeError)):
        with pytest.raises(error, match="weighting"):
            fit_collective_conductivity_window(
                [replica], reference_frame="mass center", weighting=weighting, **_WINDOW
            )
    requests = _record_requests(monkeypatch)
    for weighting in ("uniform", "inverse_time"):
        fit_collective_conductivity_window(
            [replica, replica], reference_frame="mass center", weighting=weighting, **_WINDOW
        )
    assert len(requests) == 2 and requests[1] - requests[0] == 16 * _TIMES.size


def test_single_precision_records_without_known_frame_are_fitted():
    known = _replica(0.1, drift_correction="mean of 4 particles")
    parts = _replica(0.1).species
    record = replace(
        known,
        species=replace(
            parts,
            moment_products=parts.moment_products.astype(np.float32),
            self_mean_squared=parts.self_mean_squared.astype(np.float32),
        ),
    )
    fit = fit_collective_conductivity_window(
        [known, record], reference_frame="host", **_WINDOW
    ).species
    np.testing.assert_allclose(fit.total_conductivities[0], fit.total_conductivities[1], rtol=1e-6)


def _split(**changes) -> CollectiveChargeDisplacement:
    base = _replica(0.0)
    return replace(base, species=replace(base.species, **changes))


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (replace(_replica(0.0), species=None), "all replicas or none"),
        (_split(labels=np.array([3, 12])), "other species or populations"),
        (_split(labels=np.array([11, 3])), "other species or populations"),
        (_split(site_counts=np.array([36, 70])), "other species or populations"),
        (_split(net_charges=np.array([28.0, -28.0])), "other species charges"),
        (_split(net_charges=np.array([35.0, -34.0])), "do not add up to its net_charge"),
        (_split(drift_correction="mean of 5 particles"), "another reference frame"),
        (_split(labels=np.array([3, 3])), "distinct labels"),
        (_split(moment_products=np.zeros((8, 2))), "must have shapes"),
        (_split(moment_products=np.zeros((8, 2, 2))), "do not add up to total"),
        (_split(self_mean_squared=np.ones((8, 2))), "do not add up to total"),
        (
            _split(
                moment_products=_replica(0.0).species.moment_products + [[0.0, 1.0], [-1.0, 0.0]]
            ),
            "symmetric",
        ),
        (_split(self_mean_squared=np.full((8, 2), -1.0)), "negative mean square"),
        (_split(self_mean_squared=np.full((8, 2), np.nan)), "finite"),
    ],
)
def test_replicas_with_other_or_broken_species_are_refused(second, message):
    first = _replica(0.0, drift_correction="mean of 4 particles")
    with pytest.raises(ValueError, match=f"{message}"):
        fit_collective_conductivity_window([first, second], reference_frame="host", **_WINDOW)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_different_frames_are_refused_wherever_a_record_is_missing(order):
    corrections = [None, "none", "mean of 1 particles"]
    replicas = [_replica(0.0, drift_correction=corrections[index]) for index in order]
    with pytest.raises(ValueError, match="another reference frame than replica"):
        fit_collective_conductivity_window(replicas, reference_frame="host", **_WINDOW)
    # Without the third description nothing contradicts the statement of the caller.
    agreeing = [replica for replica, index in zip(replicas, order, strict=True) if index < 2]
    fit_collective_conductivity_window(agreeing, reference_frame="host", **_WINDOW)


def test_partial_currents_need_a_reference_frame_even_for_a_neutral_total():
    with pytest.raises(ValueError, match="reference_frame is required for species"):
        fit_collective_conductivity_window([_replica(0.0)], **_WINDOW)


def test_common_motion_moves_the_parts_and_not_the_neutral_total():
    # A drift of the whole system enters each partial current but not their sum.
    positions = _walk(n_frames=20, n_sites=4)
    drifted = positions + np.arange(20.0)[:, None, None] * [0.5, 0.0, 0.0]
    fits = [
        fit_collective_conductivity_window(
            [
                collective_charge_mean_squared_displacement(
                    frames,
                    charges=[1.0, 1.0, -1.0, -1.0],
                    frame_interval=1.0,
                    lags=range(1, 8),
                    cell=None,
                    species=[0, 0, 1, 1],
                )
            ],
            reference_frame="laboratory",
            **_WINDOW,
        )
        for frames in (positions, drifted)
    ]
    np.testing.assert_allclose(
        fits[1].apparent_conductivities, fits[0].apparent_conductivities, rtol=1e-9
    )
    change = fits[1].species.total_conductivities - fits[0].species.total_conductivities
    assert change[0, 0, 0] > _SCALE
    np.testing.assert_allclose(change.sum(), 0.0, atol=1e-9 * _SCALE)
