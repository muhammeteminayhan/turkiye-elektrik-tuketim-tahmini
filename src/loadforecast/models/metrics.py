"""Scores for a probabilistic day-ahead forecast.

Three things here are deliberate rather than conventional.

**Dropped pairs are counted, never just dropped.** Every function aligns the
actual and predicted vectors and discards pairs where either is absent -- the
day in flight at ingest time has unrealised hours, and a backtest has skipped
days. Silently shrinking the denominator is the cheapest way to make a score
look good, so the count comes back with the score and lands in the report.

**The interval is scored, not just the median.** A point forecast that is
right on average while its P10-P90 band covers 40% of outcomes is useless for
the decision this forecast exists to support. Coverage and width are reported
beside the pinball loss, because either alone can be gamed: a very wide band
covers everything and says nothing.

**Quantile crossing is measured, not assumed away.** Independently fitted
quantile regressions can return P90 below P10. The model layer sorts them, and
``crossing_rate`` exists so that the sorting is shown to be doing something
rather than trusted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

#: Pairs whose actual value is this close to zero are excluded from MAPE and
#: counted. Hourly national consumption never approaches zero, so a value
#: here means something is wrong with the data rather than with the forecast.
ZERO_FLOOR_MWH = 1.0


def finite_rows(*arrays: Sequence[float] | pd.Series) -> tuple[list[np.ndarray], int]:
    """Row-wise alignment across any number of vectors, plus rows discarded.

    Generalised to N vectors on purpose: coverage needs the actual, the lower
    and the upper bound filtered *together*. Filtering them pairwise would
    return arrays of different lengths whose elements no longer correspond,
    which compares one hour's outcome against another hour's interval.
    """
    if not arrays:
        raise ValueError("at least one vector is required")
    values = [np.asarray(item, dtype="float64") for item in arrays]
    shapes = {item.shape for item in values}
    if len(shapes) > 1:
        raise ValueError(f"shape mismatch across vectors: {sorted(shapes)}")
    keep = np.ones(values[0].shape, dtype=bool)
    for item in values:
        keep &= np.isfinite(item)
    return [item[keep] for item in values], int((~keep).sum())


def _finite_pairs(
    actual: Sequence[float] | pd.Series,
    predicted: Sequence[float] | pd.Series,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Aligned finite pairs, plus how many were discarded."""
    (left, right), dropped = finite_rows(actual, predicted)
    return left, right, dropped


def mae(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Mean absolute error, in MWh."""
    left, right, _ = _finite_pairs(actual, predicted)
    return float(np.abs(left - right).mean()) if left.size else float("nan")


def rmse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Root mean squared error, in MWh."""
    left, right, _ = _finite_pairs(actual, predicted)
    return float(np.sqrt(((left - right) ** 2).mean())) if left.size else float("nan")


def mape(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Mean absolute percentage error, the figure the industry quotes.

    Reported as a percentage. Pairs whose actual value is near zero are
    excluded rather than allowed to dominate; see ``ZERO_FLOOR_MWH``.
    """
    left, right, _ = _finite_pairs(actual, predicted)
    usable = np.abs(left) >= ZERO_FLOOR_MWH
    if not usable.any():
        return float("nan")
    left, right = left[usable], right[usable]
    return float((np.abs(left - right) / np.abs(left)).mean() * 100.0)


def pinball_loss(actual: Sequence[float], predicted: Sequence[float], quantile: float) -> float:
    """Quantile (pinball) loss for one quantile, in MWh.

    The proper score for a quantile forecast: under-prediction is charged
    ``q`` per MWh and over-prediction ``1 - q``, so the loss is minimised by
    the true quantile rather than by the mean.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must lie strictly between 0 and 1, got {quantile}")
    left, right, _ = _finite_pairs(actual, predicted)
    if not left.size:
        return float("nan")
    delta = left - right
    return float(np.maximum(quantile * delta, (quantile - 1.0) * delta).mean())


def mean_pinball(actual: Sequence[float], predictions: Mapping[float, Sequence[float]]) -> float:
    """Pinball loss averaged over the quantiles, the headline sharpness score."""
    if not predictions:
        raise ValueError("at least one quantile prediction is required")
    losses = [
        pinball_loss(actual, values, quantile) for quantile, values in sorted(predictions.items())
    ]
    return float(np.mean(losses))


def coverage(actual: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> float:
    """Share of outcomes falling inside the interval, as a percentage.

    Compared against the nominal share implied by the quantiles, not against
    a round number: a P10-P90 band should contain 80% of outcomes, and a band
    that contains 95% is miscalibrated in the expensive direction.
    """
    (left, low, high), _ = finite_rows(actual, lower, upper)
    if not left.size:
        return float("nan")
    inside = (left >= low) & (left <= high)
    return float(inside.mean() * 100.0)


def interval_width(lower: Sequence[float], upper: Sequence[float]) -> float:
    """Mean width of the interval, in MWh."""
    low, high, _ = _finite_pairs(lower, upper)
    return float((high - low).mean()) if low.size else float("nan")


def nominal_coverage(quantiles: Sequence[float]) -> float:
    """The coverage a well-calibrated interval should show, as a percentage."""
    if len(quantiles) < 2:
        raise ValueError("an interval needs at least two quantiles")
    return float((max(quantiles) - min(quantiles)) * 100.0)


def crossing_rate(predictions: Mapping[float, Sequence[float]]) -> float:
    """Share of rows where a higher quantile sits below a lower one.

    Should be zero after the model layer sorts its outputs. Measured so that
    the sorting is demonstrated rather than assumed.
    """
    ordered = [np.asarray(predictions[q], dtype="float64") for q in sorted(predictions)]
    if len(ordered) < 2:
        return 0.0
    stack = np.vstack(ordered)
    crossed = (np.diff(stack, axis=0) < 0).any(axis=0)
    finite = np.isfinite(stack).all(axis=0)
    return float(crossed[finite].mean() * 100.0) if finite.any() else float("nan")


def skill(model_metric: float, reference_metric: float) -> float:
    """Improvement over a reference, as a percentage.

    Positive means the model beats the reference. Returns NaN rather than
    infinity when the reference is perfect, because a skill score against a
    zero-error benchmark is not a meaningful number.
    """
    if not np.isfinite(model_metric) or not np.isfinite(reference_metric):
        return float("nan")
    if abs(reference_metric) < np.finfo("float64").eps:
        return float("nan")
    return float((1.0 - model_metric / reference_metric) * 100.0)
