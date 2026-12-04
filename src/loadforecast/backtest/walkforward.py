"""Rolling-origin walk-forward backtest.

The point of this module is that no fold ever sees a number that would not
have existed on its issuance morning. Two separate leaks have to be stopped
to achieve that, and only one of them is about features.

**The feature side** is handled upstream: every column of the matrix came
through :mod:`loadforecast.features.cutoff`.

**The target side is handled here, and it is the subtler of the two.** A
training row issued on day ``D`` is labelled with consumption on ``D+1``. A
model fitted on the morning of day ``B`` therefore may not train on the row
issued ``B-1``, because that row's label is day ``B`` itself and only its
first hours have been published. Selecting training rows with
``issue_date < B`` -- the obvious expression, and the one that looks right --
quietly trains on the afternoon the model is about to predict. The fix is to
reuse the same gate the features use: a training row is admissible only if
its labelled hour was published by the consumption cutoff for ``B``.

A fold's model is also never refitted for each day inside the fold. That is
not a shortcut, it is the thing being measured: production retrains on a
cadence, so the backtest must carry the same staleness or it will report a
score the live system cannot reproduce.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from loadforecast.config import Settings, get_settings
from loadforecast.features.build import TARGET_COLUMN
from loadforecast.features.cutoff import latest_known_instant
from loadforecast.models.base import Forecaster
from loadforecast.models.evaluate import quantile_column

logger = logging.getLogger(__name__)

TS = "ts_utc"
MODEL_COLUMN = "model"
#: Which fold produced a row. Carried so that a per-fold diagnostic, and the
#: assertion that no fold trains on the hours it scores, can both be made
#: against the output rather than against a reading of the code.
FOLD_COLUMN = "fold"

#: Minimum labelled issuance days a fold needs before it is allowed to fit.
#: A fold thinner than this is skipped and counted rather than fitted on
#: whatever happens to be there, because a model fitted on a fortnight would
#: contribute a meaningless score to a pooled metric.
MIN_TRAIN_DAYS = 180


@dataclass(frozen=True, slots=True)
class FoldRecord:
    """What one fold did, for the report and for MLflow."""

    fold: int
    fitted_on: date
    train_days: int
    train_rows: int
    predicted_days: int
    first_target: date
    last_target: date
    detail: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "fold": self.fold,
            "fitted_on": self.fitted_on.isoformat(),
            "train_days": self.train_days,
            "train_rows": self.train_rows,
            "predicted_days": self.predicted_days,
            "first_target": self.first_target.isoformat(),
            "last_target": self.last_target.isoformat(),
            **self.detail,
        }


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Predictions for every scored hour, plus the record of how they were made."""

    predictions: pd.DataFrame
    folds: list[FoldRecord]
    skipped: dict[date, str]

    @property
    def fold_table(self) -> pd.DataFrame:
        return pd.DataFrame([record.as_dict() for record in self.folds])


def trainable_rows(
    matrix: pd.DataFrame,
    issue_date: date,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Rows whose label was already published on ``issue_date``'s morning.

    This is the target-side gate. It is expressed against the consumption
    cutoff rather than as a day offset so that it cannot drift apart from the
    publication lag the features are gated on.
    """
    settings = settings or get_settings()
    cutoff = latest_known_instant("consumption", issue_date, settings)
    usable = matrix.loc[(matrix[TS] <= cutoff) & matrix[TARGET_COLUMN].notna()]
    return usable


def fold_boundaries(issue_dates: Sequence[date], retrain_every_days: int) -> list[list[date]]:
    """Split the test issuance days into consecutive folds of equal cadence."""
    if retrain_every_days < 1:
        raise ValueError("retrain_every_days must be at least 1")
    ordered = sorted(set(issue_dates))
    return [
        ordered[start : start + retrain_every_days]
        for start in range(0, len(ordered), retrain_every_days)
    ]


def walk_forward(
    matrix: pd.DataFrame,
    build_model: Callable[[], Forecaster],
    quantiles: Sequence[float],
    start: date,
    end: date,
    retrain_every_days: int,
    settings: Settings | None = None,
    min_train_days: int = MIN_TRAIN_DAYS,
) -> BacktestResult:
    """Score a model over the test window, refitting on the given cadence."""
    settings = settings or get_settings()
    test_days = [day for day in sorted(matrix["issue_date"].unique()) if start <= day <= end]
    if not test_days:
        raise ValueError(f"no issuance days in the matrix between {start} and {end}")

    frames: list[pd.DataFrame] = []
    records: list[FoldRecord] = []
    skipped: dict[date, str] = {}

    for index, fold_days in enumerate(fold_boundaries(test_days, retrain_every_days)):
        fitted_on = fold_days[0]
        train = trainable_rows(matrix, fitted_on, settings)
        train_days = int(train["issue_date"].nunique())
        if train_days < min_train_days:
            reason = f"only {train_days} trainable days before {fitted_on}"
            for day in fold_days:
                skipped[day] = reason
            logger.warning("fold %d skipped: %s", index, reason)
            continue

        model = build_model()
        model.fit(train, quantiles)
        horizon = matrix.loc[matrix["issue_date"].isin(fold_days)]
        predictions = model.predict(horizon, quantiles)

        scored = horizon.reset_index(drop=True).copy()
        for column in predictions.columns:
            scored[column] = predictions[column].to_numpy()
        scored[MODEL_COLUMN] = model.name
        scored[FOLD_COLUMN] = index
        frames.append(scored)

        records.append(
            FoldRecord(
                fold=index,
                fitted_on=fitted_on,
                train_days=train_days,
                train_rows=len(train),
                predicted_days=len(fold_days),
                first_target=scored["target_date"].min(),
                last_target=scored["target_date"].max(),
                detail=_model_detail(model),
            )
        )
        logger.info(
            "fold %d: fitted on %s from %d days, predicted %d days",
            index,
            fitted_on,
            train_days,
            len(fold_days),
        )

    predictions = (
        pd.concat(frames, ignore_index=True) if frames else _empty_predictions(matrix, quantiles)
    )
    return BacktestResult(predictions=predictions, folds=records, skipped=skipped)


def _model_detail(model: Forecaster) -> dict[str, object]:
    """Whatever the model wants recorded about a fit, without knowing which it is.

    Each model answers for itself through an optional ``detail()``. Reading
    private attributes from here instead would be a branch per model wearing a
    getattr, and the branch for the model nobody runs any more is the one that
    rots unnoticed -- the thing the Forecaster protocol exists to avoid.
    """
    reporter = getattr(model, "detail", None)
    if not callable(reporter):
        return {}
    return dict(reporter())


def _empty_predictions(matrix: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
    columns = list(matrix.columns) + [quantile_column(quantile) for quantile in sorted(quantiles)]
    return pd.DataFrame(columns=[*columns, MODEL_COLUMN])


def staleness_days(result: BacktestResult) -> pd.Series:
    """How old the fitting model was on each scored day, in days.

    Reported because the measured residual spread grows with it: a score
    quoted without the cadence that produced it is not reproducible.
    """
    if result.predictions.empty:
        return pd.Series(dtype="int64")
    fitted = {}
    for record in result.folds:
        for offset in range(record.predicted_days):
            fitted[record.fitted_on + timedelta(days=offset)] = record.fitted_on
    issue = result.predictions["issue_date"]
    return (
        issue.map(lambda day: (day - fitted[day]).days if day in fitted else None)
        .astype("Int64")
        .rename("staleness_days")
    )
