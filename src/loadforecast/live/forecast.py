"""Produce and persist one day-ahead forecast.

The same code path the backtest scored, run forward. Nothing here reads a
value the backtest would have refused: the features come from
``build_features``, which applies the cutoff gate, and the training rows come
from ``trainable_rows``, which applies it to the labels as well.

Forecasts are written to ``forecasts/`` and committed. Raw EPIAS and
Open-Meteo payloads are not; what the repository carries is this project's
own output, which is also what makes the live score checkable by anyone who
clones it -- a predicted file dated before the outcome it predicts.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from loadforecast.backtest.walkforward import trainable_rows
from loadforecast.config import ISTANBUL, PATHS, Settings, get_settings
from loadforecast.features.build import (
    FeatureInputs,
    attach_target,
    build_features,
)
from loadforecast.features.store import load as load_matrix
from loadforecast.models.evaluate import quantile_column
from loadforecast.models.lgbm import LightGBMQuantile

logger = logging.getLogger(__name__)

TS = "ts_utc"
MODEL_NAME = "lightgbm_quantile"
#: Columns a stored forecast carries. Kept narrow on purpose: the file is a
#: record of what was claimed and when, not a copy of the feature matrix.
STORED_COLUMNS = ("ts_utc", "issue_date", "target_date", "hour_local")


class ForecastUnavailableError(RuntimeError):
    """The honest inputs for this issuance are not all there yet."""


@dataclass(frozen=True, slots=True)
class Forecast:
    """One issuance: the rows, and what produced them."""

    issue_date: date
    frame: pd.DataFrame
    detail: dict[str, object]

    @property
    def target_date(self) -> date:
        return self.frame["target_date"].iloc[0]


def forecast_path(issue_date: date, root: Path | None = None) -> Path:
    """One file per issuance, named by the day the claim was made."""
    return (root or PATHS.forecasts) / f"{issue_date.isoformat()}.csv"


def _training_matrix(
    issue_date: date,
    inputs: FeatureInputs,
    settings: Settings,
    history: pd.DataFrame | None,
) -> pd.DataFrame:
    """Labelled rows the model may learn from on this morning."""
    if history is None:
        history = load_matrix()
    labelled = (
        history if "target_mwh" in history.columns else attach_target(history, inputs.consumption)
    )
    usable = trainable_rows(labelled, issue_date, settings)
    days = int(usable["issue_date"].nunique())
    if not days:
        raise ForecastUnavailableError(f"no trainable rows before {issue_date}")
    logger.info("training on %d rows from %d issuance days", len(usable), days)
    return usable


def produce(
    issue_date: date,
    quantiles: Sequence[float] | None = None,
    settings: Settings | None = None,
    inputs: FeatureInputs | None = None,
    history: pd.DataFrame | None = None,
) -> Forecast:
    """Build the features, fit, predict. Raises rather than guessing."""
    settings = settings or get_settings()
    quantiles = tuple(quantiles or settings.quantiles)
    inputs = inputs or FeatureInputs.load()

    features = build_features(issue_date, inputs, settings)
    if features.empty:
        raise ForecastUnavailableError(f"no feature rows could be built for {issue_date}")

    train = _training_matrix(issue_date, inputs, settings, history)
    model = LightGBMQuantile(settings)
    model.fit(train, quantiles)
    predictions = model.predict(features, quantiles)

    frame = features.loc[:, [column for column in STORED_COLUMNS if column in features.columns]]
    frame = frame.reset_index(drop=True).copy()
    for column in predictions.columns:
        frame[column] = predictions[column].to_numpy()
    frame["model"] = MODEL_NAME
    frame["issued_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")

    detail = {
        "issue_date": issue_date.isoformat(),
        "model": MODEL_NAME,
        "quantiles": list(quantiles),
        "train_rows": len(train),
        "train_days": int(train["issue_date"].nunique()),
        "first_train_date": train["issue_date"].min().isoformat(),
        **model.detail(),
    }
    return Forecast(issue_date=issue_date, frame=frame, detail=detail)


def write(forecast: Forecast, root: Path | None = None) -> Path:
    """Persist the claim, and the note saying how it was made."""
    target = forecast_path(forecast.issue_date, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    forecast.frame.to_csv(target, index=False)
    target.with_suffix(".json").write_text(
        json.dumps(forecast.detail, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return target


def run(
    issue_date: date | None = None,
    settings: Settings | None = None,
    root: Path | None = None,
) -> Path:
    """Forecast for a day and write it. Defaults to today, in local time."""
    settings = settings or get_settings()
    # Local, not UTC: the issuance is a Turkish morning, and in the hours
    # after midnight UTC the two disagree about which day that is.
    issue_date = issue_date or datetime.now(ISTANBUL).date()
    return write(produce(issue_date, settings=settings), root=root)


def load(issue_date: date, root: Path | None = None) -> pd.DataFrame:
    """Read a stored forecast back, with its timestamps parsed."""
    path = forecast_path(issue_date, root)
    if not path.exists():
        raise FileNotFoundError(f"no stored forecast for {issue_date}: {path}")
    frame = pd.read_csv(path, parse_dates=[TS])
    frame[TS] = pd.to_datetime(frame[TS], utc=True)
    return frame


def load_all(root: Path | None = None) -> pd.DataFrame:
    """Every stored forecast, stacked. Empty frame when there are none yet."""
    folder = root or PATHS.forecasts
    files = sorted(folder.glob("*.csv")) if folder.exists() else []
    if not files:
        return pd.DataFrame(
            columns=[
                TS,
                "issue_date",
                "target_date",
                *(quantile_column(q) for q in (0.1, 0.5, 0.9)),
            ]
        )
    frames = []
    for path in files:
        frame = pd.read_csv(path, parse_dates=[TS])
        frame[TS] = pd.to_datetime(frame[TS], utc=True)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "Forecast",
    "ForecastUnavailableError",
    "forecast_path",
    "load",
    "load_all",
    "produce",
    "run",
    "write",
]
