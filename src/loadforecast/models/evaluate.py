"""Assemble the scores for a forecast frame.

Kept apart from :mod:`loadforecast.models.metrics`, which holds the vector
mathematics and nothing else. This module knows about column names, groups and
reference forecasts; that split keeps the arithmetic testable against values
worked out by hand.

The breakdowns are not decoration. A day-ahead load forecast fails unevenly:
it fails at the morning ramp, on bayram eves, and in the first days after a
regime change. A single national MAPE averages those away, and a model chosen
on that one number is chosen partly blind.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from loadforecast.features.build import TARGET_COLUMN
from loadforecast.models import metrics

#: Meteorological seasons by month. A modelling choice, not a measurement:
#: Turkish load responds to heating and cooling, and these boundaries are the
#: conventional ones rather than ones fitted to this series.
SEASONS: dict[int, str] = {
    12: "kis",
    1: "kis",
    2: "kis",
    3: "ilkbahar",
    4: "ilkbahar",
    5: "ilkbahar",
    6: "yaz",
    7: "yaz",
    8: "yaz",
    9: "sonbahar",
    10: "sonbahar",
    11: "sonbahar",
}


def quantile_column(quantile: float) -> str:
    """Column name for a quantile: 0.1 becomes ``p10``."""
    return f"p{quantile * 100:g}"


def quantile_columns(quantiles: Sequence[float]) -> dict[float, str]:
    return {quantile: quantile_column(quantile) for quantile in quantiles}


def _predictions(frame: pd.DataFrame, quantiles: Sequence[float]) -> dict[float, np.ndarray]:
    columns = quantile_columns(quantiles)
    missing = [name for name in columns.values() if name not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing prediction column(s): {missing}")
    return {quantile: frame[name].to_numpy(dtype="float64") for quantile, name in columns.items()}


def _interval(quantiles: Sequence[float]) -> tuple[float, float]:
    return min(quantiles), max(quantiles)


def point_scores(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    """The three point metrics, on whichever series is the point forecast."""
    return {
        "mape_pct": metrics.mape(actual, predicted),
        "mae_mwh": metrics.mae(actual, predicted),
        "rmse_mwh": metrics.rmse(actual, predicted),
    }


def interval_scores(
    actual: Sequence[float],
    predictions: Mapping[float, Sequence[float]],
    quantiles: Sequence[float],
) -> dict[str, float]:
    """Calibration and sharpness, which must be read together.

    Coverage alone rewards a uselessly wide band and width alone rewards an
    overconfident one, so the gap against nominal coverage is reported beside
    the width rather than instead of it.
    """
    low, high = _interval(quantiles)
    observed = metrics.coverage(actual, predictions[low], predictions[high])
    nominal = metrics.nominal_coverage(quantiles)
    width = metrics.interval_width(predictions[low], predictions[high])
    mean_actual = float(np.nanmean(np.asarray(actual, dtype="float64")))
    return {
        "coverage_pct": observed,
        "nominal_coverage_pct": nominal,
        "coverage_gap_pp": observed - nominal,
        "interval_width_mwh": width,
        "interval_width_pct_of_mean": (
            width / mean_actual * 100.0
            if np.isfinite(mean_actual) and mean_actual
            else float("nan")
        ),
        "mean_pinball_mwh": metrics.mean_pinball(actual, predictions),
        "crossing_pct": metrics.crossing_rate(predictions),
    }


def evaluate(
    frame: pd.DataFrame,
    quantiles: Sequence[float],
    target: str = TARGET_COLUMN,
) -> dict[str, object]:
    """Every score for one forecast frame, with the sample size beside them.

    ``observations`` and ``dropped`` are part of the result rather than a log
    line: a metric computed on a quietly reduced sample is the single easiest
    way for this project to deceive itself.
    """
    predictions = _predictions(frame, quantiles)
    actual = frame[target].to_numpy(dtype="float64")
    low, high = _interval(quantiles)
    _, dropped = metrics.finite_rows(actual, predictions[low], predictions[high])
    median = predictions[_median_quantile(quantiles)]
    result: dict[str, object] = {
        "observations": int(len(actual) - dropped),
        "dropped": dropped,
        "days": int(frame["target_date"].nunique()) if "target_date" in frame else None,
    }
    result.update(point_scores(actual, median))
    result.update(interval_scores(actual, predictions, quantiles))
    result["pinball_mwh"] = {
        str(quantile): metrics.pinball_loss(actual, values, quantile)
        for quantile, values in sorted(predictions.items())
    }
    return result


def _median_quantile(quantiles: Sequence[float]) -> float:
    """The quantile used as the point forecast: the one nearest 0.5."""
    return min(quantiles, key=lambda value: abs(value - 0.5))


def skill_against(
    frame: pd.DataFrame,
    reference_column: str,
    quantiles: Sequence[float],
    target: str = TARGET_COLUMN,
) -> dict[str, float]:
    """Skill of the median forecast over a reference point forecast.

    Scored on the rows where *both* are present, so the comparison is not
    decided by one of them having more data. EPIAS has at least one day with
    no official plan, which is exactly how such a comparison goes wrong.
    """
    if reference_column not in frame.columns:
        raise KeyError(f"frame is missing the reference column {reference_column!r}")
    median_name = quantile_column(_median_quantile(quantiles))
    both = frame[[target, median_name, reference_column]].dropna()
    model = point_scores(both[target], both[median_name])
    other = point_scores(both[target], both[reference_column])
    return {
        "reference": reference_column,
        "observations": len(both),
        "model_mape_pct": model["mape_pct"],
        "reference_mape_pct": other["mape_pct"],
        "mape_skill_pct": metrics.skill(model["mape_pct"], other["mape_pct"]),
        "mae_skill_pct": metrics.skill(model["mae_mwh"], other["mae_mwh"]),
        "rmse_skill_pct": metrics.skill(model["rmse_mwh"], other["rmse_mwh"]),
    }


def with_breakdown_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the grouping columns the breakdowns use.

    ``day_kind`` is assigned by masking in order of increasing precedence, so
    that a bayram eve falling on a Saturday is reported as a half day rather
    than as a weekend. Written as a sequence of masks rather than nested
    conditionals because the precedence *is* the logic here.
    """
    result = frame.copy()
    if "month" in result.columns:
        result["season"] = result["month"].map(SEASONS)

    kind = pd.Series("is_gunu", index=result.index, dtype="object")
    for column, label in (
        ("is_weekend", "hafta_sonu"),
        ("is_half_day", "yarim_gun"),
        ("is_holiday", "tatil"),
    ):
        if column in result.columns:
            kind = kind.mask(result[column].astype(bool), label)
    result["day_kind"] = kind
    return result


def breakdown(
    frame: pd.DataFrame,
    by: str,
    quantiles: Sequence[float],
    target: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Scores per group, so uneven failure is visible rather than averaged."""
    if by not in frame.columns:
        raise KeyError(f"frame is missing the grouping column {by!r}")
    rows = []
    for value, group in frame.groupby(by, dropna=False, observed=True):
        scores = evaluate(group, quantiles, target)
        scores.pop("pinball_mwh", None)
        rows.append({by: value, **scores})
    return pd.DataFrame(rows).sort_values(by, ignore_index=True)
