"""The contract every forecaster in this project satisfies.

Kept deliberately small. A backtest that has to know which model it is driving
ends up with a branch per model, and the branch for the model nobody runs any
more is the one that silently rots.

Quantile sorting lives here rather than inside each model because the problem
is shared: quantile regressions fitted independently have no mechanism forcing
P90 above P10, and a crossed interval is not merely untidy -- it makes
coverage and width meaningless. Sorting is the standard remedy and it is
applied in one place, with ``metrics.crossing_rate`` measuring what it had to
fix rather than trusting that it did.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from loadforecast.models.evaluate import quantile_column


@runtime_checkable
class Forecaster(Protocol):
    """A model that turns a feature matrix into quantile predictions."""

    name: str

    def fit(self, train: pd.DataFrame, quantiles: Sequence[float]) -> None:
        """Learn from a training matrix that already carries ``target_mwh``."""

    def predict(self, features: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        """Return one column per quantile, named ``p10``, ``p50`` and so on."""


def sort_quantiles(frame: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
    """Force the quantile columns into non-decreasing order, row by row.

    Returns a new frame; the input is left alone, because a model that mutates
    the caller's predictions makes a before-and-after crossing measurement
    impossible.
    """
    columns = [quantile_column(quantile) for quantile in sorted(quantiles)]
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing quantile column(s): {missing}")
    result = frame.copy()
    values = np.sort(result[columns].to_numpy(dtype="float64"), axis=1)
    for position, name in enumerate(columns):
        result[name] = values[:, position]
    return result


def empty_predictions(index: pd.Index, quantiles: Sequence[float]) -> pd.DataFrame:
    """An all-null prediction frame of the right shape."""
    return pd.DataFrame(
        {quantile_column(quantile): np.nan for quantile in sorted(quantiles)},
        index=index,
    )
