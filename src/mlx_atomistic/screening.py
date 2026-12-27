"""How well a score ranks known positives when only a fixed number can be tested."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic import _admission

__all__ = ["ScreeningMetrics", "compute_screening_metrics"]


@dataclass(frozen=True)
class ScreeningMetrics:
    """Counts and ranking quality for one set of candidates and one budget.

    Attributes:
        n_candidates: Number of candidates, with and without a score.
        n_positives: Number of positives among all candidates.
        n_scored: Number of candidates with a score.
        budget: Number of candidates that can be tested.
        min_hits: Fewest positives that the budget can find. It differs from ``max_hits``
            only if equal scores compete for the last places.
        max_hits: Most positives that the budget can find.
        expected_hits: Mean number of positives if the last places are drawn uniformly
            from the candidates with that equal score.
        precision: ``expected_hits / budget``. Places without a scored candidate count.
        recall: ``expected_hits / n_positives``.
        enrichment: ``precision`` divided by the share of positives among all candidates.
            A random choice has 1 on average.
        average_precision: Noninterpolated average precision of the whole ranking. It does
            not depend on the budget.
    """

    n_candidates: int
    n_positives: int
    n_scored: int
    budget: int
    min_hits: int
    max_hits: int
    expected_hits: float
    precision: float
    recall: float
    enrichment: float
    average_precision: float

    @property
    def score_coverage(self) -> float:
        """Share of the candidates that have a score."""

        return self.n_scored / self.n_candidates


def _length(values: object, name: str) -> int:
    """Return the length of a vector without converting it."""

    shape: tuple[int, ...] = ()
    if hasattr(values, "shape"):
        shape = tuple(values.shape)
    elif isinstance(values, Sequence) and not any(
        hasattr(item, "__len__") and getattr(item, "shape", None) != () for item in values
    ):
        shape = (len(values),)
    if len(shape) != 1 or shape[0] == 0:
        raise ValueError(f"{name} must be one-dimensional with at least one value")
    return int(shape[0])


def _read_scores(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the scores in a type that keeps every difference between them."""

    values = np.asarray(scores)
    if values.dtype.kind not in "iuf":
        raise TypeError("scores must contain real numbers")
    if not hasattr(scores, "dtype"):
        for item in scores:
            if isinstance(item, (bool, np.bool_)):
                raise TypeError("scores must contain real numbers")
            # NumPy turns integers next to a float into float64.
            if (
                values.dtype.kind == "f"
                and isinstance(item, (int, np.integer))
                and int(float(item)) != item
            ):
                raise ValueError("scores mix floats with an integer that float64 cannot hold")
    if values.dtype.kind == "f" and np.any(np.isinf(values)):
        raise ValueError("scores must not be infinite. Use NaN for a failed evaluation")
    return values


def compute_screening_metrics(
    labels: Sequence[bool] | Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    budget: int,
    higher_is_better: bool,
) -> ScreeningMetrics:
    """Measure how many positives a score finds within a fixed number of tests.

    The candidates are tested in the order of their scores until the budget is spent. For
    predicted distances from the convex hull, where a lower value is better::

        metrics = compute_screening_metrics(
            [1, 0, 1, 0], [0.0, -0.0996, -0.1, -0.1], budget=1, higher_is_better=False
        )
        metrics.min_hits, metrics.max_hits, metrics.enrichment  # 0, 1, 1.0

    **Equal scores.** They have no order. If they compete for the last places, the result
    gives the fewest and the most positives that can be found and the mean over a uniform
    draw. Precision, recall and enrichment use this mean, so the order of the input does not
    matter. Scores are compared exactly as supplied. Round them first if small differences
    have no meaning.

    **Failed evaluations.** Mark them with NaN. They are never tested, but they stay in all
    counts. A positive without a score is a miss. If the budget exceeds the number of scores,
    the empty places lower the precision.

    **Average precision.** It sums, over the distinct scores from the best to the worst, the
    gain in recall times the precision among all candidates down to that score. Positives
    without a score add nothing, and the value is zero if no positive has one.

    **What it does not measure.** Only the order of the scores counts. Whether a predicted
    value lies on the right side of a physical threshold is another question. Such a
    threshold selects its own number of candidates and depends on the scale and the offset
    of the scores. The result holds for these candidates and labels. It carries no uncertainty
    and says nothing about overlap with the data on which the score was trained.

    Args:
        labels: 1 or ``True`` for each positive and 0 or ``False`` for every other
            candidate, with shape ``(n_candidates,)``. Each candidate has one row.
        scores: Real score of each candidate in the same order, or NaN if it has none.
        budget: Number of candidates that can be tested, from 1 to ``n_candidates``.
        higher_is_better: Whether the highest score is tested first. There is no default.

    Returns:
        The counts, the range and mean of the hits, precision, recall, enrichment and
        average precision.

    Raises:
        TypeError: If an input has the wrong type or is not real.
        ValueError: If the inputs are empty, not one-dimensional or of different lengths, a
            label is neither 0 nor 1, no label is positive, a score is infinite, or the
            budget is out of range.
        MemoryError: If the shared memory budget refuses the workspace.
    """

    if not isinstance(higher_is_better, (bool, np.bool_)):
        raise TypeError("higher_is_better must be True or False")
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)):
        raise TypeError("budget must be an integer")
    budget = int(budget)
    n_candidates = _length(labels, "labels")
    if _length(scores, "scores") != n_candidates:
        raise ValueError("labels and scores must have the same length")
    if not 1 <= budget <= n_candidates:
        raise ValueError(f"budget must be between 1 and {n_candidates}, got {budget}")
    # Both inputs, the order, and the counts and terms for each distinct score.
    _admission.admit(additional_bytes=88 * n_candidates + 65_536)

    values = _read_scores(scores)
    marks = np.asarray(labels)
    if marks.dtype.kind not in "biuf":
        raise TypeError("labels must be 0 or 1")
    positive = marks == 1
    if not np.all(positive | (marks == 0)):
        raise ValueError("labels must be 0 or 1")
    n_positives = int(np.count_nonzero(positive))
    if n_positives == 0:
        raise ValueError("labels must contain at least one positive")

    # NumPy sorts NaN to the end.
    n_scored = n_candidates - int(np.count_nonzero(np.isnan(values)))
    order = np.argsort(values)[:n_scored]
    if higher_is_better:
        order = order[::-1]
    ranked = values[order]
    # Number of candidates and of positives down to the last one with each distinct score.
    last = np.ones(n_scored, dtype=np.bool_)
    np.not_equal(ranked[1:], ranked[:-1], out=last[:-1])
    seen = np.flatnonzero(last) + 1
    found = np.cumsum(positive[order], dtype=np.int64)[last]
    gained = np.diff(found, prepend=0)
    average_precision = math.fsum((gained * (found / seen)).data) / n_positives

    # The budget ends within one group of equal scores or after the last one.
    group = int(np.searchsorted(seen, budget))
    before, hits = (int(seen[group - 1]), int(found[group - 1])) if group else (0, 0)
    places, tied, tied_hits = 0, 1, 0
    if group < len(seen):
        places, tied, tied_hits = budget - before, int(seen[group]) - before, int(gained[group])
    # Integers keep the mean number of hits exact until the one division.
    scaled = hits * tied + places * tied_hits
    return ScreeningMetrics(
        n_candidates=n_candidates,
        n_positives=n_positives,
        n_scored=n_scored,
        budget=budget,
        min_hits=hits + max(0, places - (tied - tied_hits)),
        max_hits=hits + min(places, tied_hits),
        expected_hits=scaled / tied,
        precision=scaled / (tied * budget),
        recall=scaled / (tied * n_positives),
        enrichment=scaled * n_candidates / (tied * budget * n_positives),
        average_precision=average_precision,
    )
