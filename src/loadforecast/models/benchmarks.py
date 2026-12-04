"""Benchmarks a real model has to beat to be worth deploying.

A day-ahead load forecast with a 2% MAPE sounds respectable until you learn
that repeating last week's values scores 4%. These benchmarks exist so the
headline number is reported as a margin rather than in isolation.

The seasonal naive here is probabilistic, not a bare point forecast. Comparing
a quantile model against a point benchmark on MAPE alone would leave the
interval -- the part that is actually hard -- unchallenged, so the benchmark
carries an interval of its own, built from its residual distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from loadforecast.features.build import TARGET_COLUMN
from loadforecast.models.base import sort_quantiles
from loadforecast.models.evaluate import quantile_column

#: The lag the seasonal naive repeats: same hour, same weekday, one week back.
#: Already a gated feature of the matrix, so the benchmark inherits the same
#: leakage guarantee as the models rather than needing its own argument.
SEASONAL_LAG_COLUMN = "load_lag_7d"
#: The EPIAS load plan, carried through the pipeline as a benchmark rather
#: than a feature. Named once here because five modules referred to the same
#: string and a rename would have reached only some of them.
OFFICIAL_COLUMN = "official_mwh"
HOUR_COLUMN = "hour_local"


class SeasonalNaive:
    """Last week's same hour, with an interval from its own residuals.

    Fitted per hour of the day, because the residual spread of a weekly
    repeat is not constant: the overnight trough repeats far more reliably
    than the morning ramp, and a single spread would be too wide at 04:00 and
    too narrow at 08:00.
    """

    name = "seasonal_naive"

    def __init__(self, lag_column: str = SEASONAL_LAG_COLUMN) -> None:
        self.lag_column = lag_column
        self._by_hour: dict[tuple[int, float], float] = {}
        self._global: dict[float, float] = {}

    def fit(self, train: pd.DataFrame, quantiles: Sequence[float]) -> None:
        residual = train[TARGET_COLUMN] - train[self.lag_column]
        usable = pd.DataFrame({HOUR_COLUMN: train[HOUR_COLUMN], "residual": residual}).dropna()
        if usable.empty:
            raise ValueError("no usable rows to fit the seasonal naive benchmark")
        self._global = {
            quantile: float(usable["residual"].quantile(quantile)) for quantile in quantiles
        }
        self._by_hour = {}
        for hour, group in usable.groupby(HOUR_COLUMN):
            for quantile in quantiles:
                self._by_hour[(int(hour), quantile)] = float(group["residual"].quantile(quantile))

    def predict(self, features: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        if not self._global:
            raise ValueError("the benchmark must be fitted before it predicts")
        base = features[self.lag_column].to_numpy(dtype="float64")
        hours = features[HOUR_COLUMN].to_numpy()
        result = pd.DataFrame(index=features.index)
        for quantile in sorted(quantiles):
            # An hour the training window never contained falls back to the
            # pooled residual rather than to zero, which would silently
            # present the point forecast as a zero-width interval.
            offsets = np.array(
                [self._by_hour.get((int(hour), quantile), self._global[quantile]) for hour in hours]
            )
            result[quantile_column(quantile)] = base + offsets
        return sort_quantiles(result, quantiles)


def official_reference(
    matrix: pd.DataFrame,
    load_plan: pd.Series,
    column: str = OFFICIAL_COLUMN,
) -> pd.DataFrame:
    """Attach the EPIAS load plan for the target hours as a reference column.

    **Not a feature, and the comparison is not symmetric.** At the 10:00
    issuance the plan for the target day has not been published -- the gate
    puts it at 14:00 local on day D -- so this project forecasts four hours
    earlier than the benchmark it is measured against. That handicap runs in
    this project's favour and is stated in the report rather than buried.

    The 14:00 publication time is itself a sourced assumption from the
    day-ahead market timeline, not a measurement; Phase 6's live run is what
    will settle it. If the true time turns out to be before 10:00, the plan
    becomes a legitimate feature and this framing changes.
    """
    result = matrix.copy()
    result[column] = load_plan.reindex(pd.DatetimeIndex(matrix["ts_utc"])).to_numpy()
    return result
