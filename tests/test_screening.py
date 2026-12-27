"""Ranking metrics for a fixed budget against enumeration and a published fixture."""

from __future__ import annotations

import itertools
import math
import tracemalloc
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic import _admission, screening
from mlx_atomistic.screening import compute_screening_metrics

# Distances from the convex hull in the threshold test of Matbench Discovery 1.4.0. A true
# distance of at most zero is a hit, and a lower prediction is better.
_HITS = (np.array([-0.1, 0.0004, -0.2, 0.5]) <= 0.0).astype(int)
_PREDICTED = np.array([0.0, -0.0996, -0.1, -0.1])


def _enumerated(labels, scores, budget, higher):
    """Return the hits of every order that respects the scores, and the average precision."""

    keys = {i: -s if higher else s for i, s in enumerate(scores) if not math.isnan(s)}
    hits = [
        sum(int(labels[i]) for i in order[:budget])
        for order in itertools.permutations(keys)
        if all(keys[a] <= keys[b] for a, b in itertools.pairwise(order))
    ]
    total = Fraction(0)
    for key in set(keys.values()):
        top = [i for i in keys if keys[i] <= key]
        gain = sum(int(labels[i]) for i in top if keys[i] == key)
        total += gain * Fraction(sum(int(labels[i]) for i in top), len(top))
    return hits, total / sum(int(label) for label in labels)


@pytest.mark.parametrize(
    ("budget", "span", "precision", "enrichment"),
    [(1, (0, 1), 1 / 2, 1.0), (3, (1, 1), 1 / 3, 2 / 3), (4, (2, 2), 1 / 2, 1.0)],
)
def test_published_fixture(budget, span, precision, enrichment):
    result = compute_screening_metrics(_HITS, _PREDICTED, budget=budget, higher_is_better=False)
    assert (result.min_hits, result.max_hits) == span
    assert (result.precision, result.enrichment) == (precision, enrichment)
    assert result.recall == precision * budget / 2
    assert (result.n_candidates, result.n_positives, result.n_scored) == (4, 2, 4)
    # An arbitrary order inside the first tie could give 3/4.
    assert result.average_precision == 0.5
    first = compute_screening_metrics(_HITS[:3], _PREDICTED[:3], budget=1, higher_is_better=False)
    assert first.average_precision == pytest.approx(5 / 6, rel=1e-15)


@pytest.mark.parametrize("higher", [False, True])
@pytest.mark.parametrize(
    "scores",
    [
        [3.0, 1.0, 2.0, 5.0, 4.0, 0.0],
        [1.0, 2.0, 1.0, 1.0, 1.0, 0.0],
        [1.0, math.nan, 1.0, 2.0, math.nan, 1.0],
        [0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
    ],
)
def test_every_budget_agrees_with_all_orders_of_equal_scores(scores, higher):
    labels = [1, 0, 0, 1, 1, 0]
    turned = [4, 2, 5, 0, 3, 1]
    for budget in range(1, 7):
        result = compute_screening_metrics(labels, scores, budget=budget, higher_is_better=higher)
        hits, average_precision = _enumerated(labels, scores, budget, higher)
        mean = Fraction(sum(hits), len(hits))
        assert (result.min_hits, result.max_hits) == (min(hits), max(hits))
        assert result.expected_hits == float(mean)
        assert result.precision == float(mean / budget)
        assert result.recall == float(mean / 3)
        assert result.enrichment == float(mean / budget * 2)
        assert result.average_precision == pytest.approx(float(average_precision), rel=1e-15)
        assert result == compute_screening_metrics(
            np.array(labels, dtype=bool)[turned],
            np.array(scores)[turned],
            budget=budget,
            higher_is_better=higher,
        )


def test_failed_evaluations_are_misses_and_leave_places_empty():
    result = compute_screening_metrics(
        [1, 0, 1, 1], [math.nan, 2.0, 3.0, math.nan], budget=3, higher_is_better=True
    )
    assert (result.n_scored, result.score_coverage) == (2, 0.5)
    assert (result.min_hits, result.max_hits, result.expected_hits) == (1, 1, 1.0)
    assert (result.precision, result.recall) == (1 / 3, 1 / 3)
    assert result.enrichment == 4 / 9
    assert result.average_precision == 1 / 3

    nothing = compute_screening_metrics([1, 0], [math.nan] * 2, budget=1, higher_is_better=True)
    assert (nothing.n_scored, nothing.max_hits, nothing.average_precision) == (0, 0, 0.0)
    assert (nothing.precision, nothing.recall, nothing.enrichment) == (0.0, 0.0, 0.0)


def test_close_scores_stay_distinct():
    # As float64 the two integers would be equal.
    for scores in ([2**53, 2**53 + 1], np.array([2**53, 2**53 + 1])):
        result = compute_screening_metrics([0, 1], scores, budget=1, higher_is_better=True)
        assert (result.min_hits, result.average_precision) == (1, 1.0)
    with pytest.raises(ValueError, match="float64 cannot hold"):
        compute_screening_metrics([0, 1], [0.5, 2**53 + 1], budget=1, higher_is_better=True)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"labels": [1, 0]}, ValueError, "same length"),
        ({"labels": [], "scores": []}, ValueError, "one-dimensional"),
        ({"labels": np.ones((3, 1))}, ValueError, "one-dimensional"),
        ({"scores": [[1.0], [2.0], [3.0]]}, ValueError, "one-dimensional"),
        ({"labels": [1, 0, 2]}, ValueError, "0 or 1"),
        ({"labels": [1.0, 0.0, math.nan]}, ValueError, "0 or 1"),
        ({"labels": [1, 0, None]}, TypeError, "0 or 1"),
        ({"labels": [0, 0, 0]}, ValueError, "at least one positive"),
        ({"scores": [1.0, 2.0, math.inf]}, ValueError, "infinite"),
        ({"scores": [1.0, 2.0, None]}, TypeError, "real numbers"),
        ({"scores": [1.0, 2.0, True]}, TypeError, "real numbers"),
        ({"scores": [1.0, 2.0, 1.0j]}, TypeError, "real numbers"),
        ({"budget": 0}, ValueError, "between 1 and 3"),
        ({"budget": 4}, ValueError, "between 1 and 3"),
        ({"budget": 1.0}, TypeError, "integer"),
        ({"budget": True}, TypeError, "integer"),
        ({"higher_is_better": 1}, TypeError, "True or False"),
    ],
)
def test_unsuitable_input_is_refused(changes, error, message):
    inputs = {"labels": [1, 0, 1], "scores": [1.0, 2.0, 3.0], "budget": 1}
    inputs |= {"higher_is_better": True} | changes
    with pytest.raises(error, match=message):
        compute_screening_metrics(inputs.pop("labels"), inputs.pop("scores"), **inputs)


def test_one_memory_request_comes_first_and_covers_the_work(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    scores = np.random.default_rng(9).normal(size=4000).tolist()
    labels = [0, 1] * 2000
    options = {"budget": 100, "higher_is_better": True}
    compute_screening_metrics(labels, scores, **options)
    requests.clear()
    tracemalloc.start()
    compute_screening_metrics(labels, scores, **options)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert peak < requests[0] < 3 * peak

    def refuse(*, additional_bytes: int) -> None:
        raise MemoryError("refused")

    # Only the scalar types are left, so any conversion before the request would fail.
    monkeypatch.setattr(screening, "np", SimpleNamespace(bool_=np.bool_, integer=np.integer))
    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="refused"):
        compute_screening_metrics(labels, scores, **options)
