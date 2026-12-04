"""N-HiTS adapter, measured against LightGBM in the backtest only.

Why a sequence model is here at all. LightGBM sees the load through hand-built
lags: six daily lags, three rolling windows, a same-weekday mean. Those
features encode a prior about which parts of the past matter. N-HiTS is given
the hourly series itself and left to find that structure, so a gap between the
two says something about whether the hand-built prior is doing real work. A
tie is an informative result, not a failure.

What the two models are shown is deliberately matched to the gate rather than
to each other's convenience:

* History stops at ``latest_known_instant("consumption", issue_date)`` -- the
  same cutoff the feature lags are built from.
* The exogenous temperature is ``fc_temperature``, the day-ahead forecast, for
  history hours as well as horizon hours. Every hour of the series carries the
  forecast made by whichever issuance targeted it, and for the hours between
  the cutoff and the target day that issuance is the previous day's, published
  before this one. Using the observed temperature for history and the forecast
  for the horizon would train the network on a relationship it never meets at
  issuance, which is the same mismatch the weather leakage experiment exists
  to measure.
* The horizon is computed from the gate, not assumed. It spans the cutoff to
  the last target hour, which is 39 hours under the current publication
  shapes; if a shape changes the number changes with it.

Known limitation, declared rather than tuned away: N-HiTS runs at a modest
step budget because the backtest refits it 47 times. It is a fair comparison
of two models trained with comparable effort, not a search for the best
achievable N-HiTS.
"""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from loadforecast.config import Settings, get_settings
from loadforecast.features.cutoff import latest_known_instant
from loadforecast.models.base import empty_predictions, sort_quantiles
from loadforecast.models.evaluate import quantile_column

logger = logging.getLogger(__name__)

TS = "ts_utc"
TARGET_COLUMN = "target_mwh"
TEMPERATURE_COLUMN = "fc_temperature"
SERIES_ID = "tr"
#: neuralforecast names MQLoss outputs after the interval, not the quantile:
#: with quantiles 0.1/0.5/0.9 the columns come back as ``-lo-80.0``,
#: ``-median`` and ``-hi-80.0``. Verified against the installed package rather
#: than assumed, because the obvious guess (``-q-10``) is wrong.
MODEL_ALIAS = "NHITS"


def _quiet_backend() -> None:
    """Keep lightning's console output out of the backtest log."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    for name in ("pytorch_lightning", "lightning.pytorch", "lightning_fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module="neuralforecast")
    # Lightning re-emits a pytree deprecation on every fit and every predict,
    # which in a 47-fold backtest buries the lines worth reading.
    warnings.filterwarnings("ignore", message=".*LeafSpec.*")
    for category in (DeprecationWarning, FutureWarning):
        warnings.filterwarnings("ignore", category=category, module=r".*pytorch_lightning.*")


def series_from_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Recover the hourly series the network trains on, from the matrix.

    Each hour appears as the target of exactly one issuance, so dropping
    duplicate timestamps rebuilds the series without a second source to keep
    in step. ``target_mwh`` is the realised consumption and needs no gate here
    -- the gate is applied when the series is *read*, in ``_history``.
    """
    columns = [TS, TARGET_COLUMN, TEMPERATURE_COLUMN]
    series = (
        matrix.loc[:, columns].drop_duplicates(subset=[TS]).sort_values(TS).reset_index(drop=True)
    )
    return series


def last_contiguous_run(series: pd.DataFrame) -> pd.DataFrame:
    """The longest unbroken hourly stretch at the end of the series.

    The matrix has a 22-day hole where the target-day weather was missing, and
    a network trained across a hole would be learning that a jump of three
    weeks is an ordinary step. Interpolating the hole would mean inventing
    three weeks of consumption to feed a model, so the stretch after it is
    used instead and the backtest window for this model shortens to match.
    """
    stamps = pd.DatetimeIndex(series[TS])
    breaks = np.flatnonzero(stamps.to_series().diff().to_numpy() != np.timedelta64(1, "h"))
    start = int(breaks[-1]) if len(breaks) else 0
    if start:
        logger.warning(
            "series has a break before %s; using the %d contiguous hours after it",
            stamps[start],
            len(series) - start,
        )
    return series.iloc[start:].reset_index(drop=True)


def _repair_gaps(series: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Interpolate isolated missing observations, and say how many."""
    missing = int(series[TARGET_COLUMN].isna().sum())
    if not missing:
        return series, 0
    repaired = series.copy()
    repaired[TARGET_COLUMN] = repaired[TARGET_COLUMN].interpolate(limit_direction="both")
    logger.warning("interpolated %d missing hours of consumption for the network", missing)
    return repaired, missing


def _long_frame(series: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    """The ``unique_id``/``ds``/``y`` shape neuralforecast expects."""
    frame = pd.DataFrame(
        {
            "unique_id": SERIES_ID,
            # Timestamps go in naive; the instants stay UTC, so the series is
            # regular across the October clock change that local time would
            # fold back on itself.
            "ds": pd.DatetimeIndex(series[TS]).tz_convert(None),
            TEMPERATURE_COLUMN: series[TEMPERATURE_COLUMN].to_numpy(dtype="float64"),
        }
    )
    if with_target:
        frame["y"] = series[TARGET_COLUMN].to_numpy(dtype="float64")
    return frame


class NHiTSQuantile:
    """A probabilistic N-HiTS, driven by the same walk-forward as LightGBM."""

    name = "nhits_quantile"

    def __init__(self, settings: Settings | None = None, series: pd.DataFrame | None = None):
        self.settings = settings or get_settings()
        self._series = series
        self._nf = None
        self._horizon_hours = 0
        self._interpolated = 0
        self._column_for: dict[float, str] = {}
        self._fit_rows = 0
        self._served = 0
        self._unservable: dict[date, str] = {}

    # -- horizon ---------------------------------------------------------
    def _needed_horizon(self, matrix: pd.DataFrame) -> int:
        """Hours from the cutoff to the last target hour, over all issuances."""
        spans: list[int] = []
        for issue_date, group in matrix.groupby("issue_date"):
            cutoff = latest_known_instant("consumption", issue_date, self.settings)
            last = pd.Timestamp(group[TS].max())
            spans.append(int((last - cutoff).total_seconds() // 3600))
        if not spans:
            raise ValueError("cannot size the horizon from an empty matrix")
        if len(set(spans)) > 1:
            logger.warning(
                "issuances need horizons between %d and %d hours; sizing to the longest",
                min(spans),
                max(spans),
            )
        return max(spans)

    # -- history ---------------------------------------------------------
    def _history(self, issue_date: date) -> pd.DataFrame:
        """Series rows publishable at this issuance, through the same gate."""
        if self._series is None:
            raise ValueError("NHiTSQuantile needs the hourly series; pass series=")
        cutoff = latest_known_instant("consumption", issue_date, self.settings)
        return self._series.loc[self._series[TS] <= cutoff]

    def _future(self, issue_date: date) -> pd.DataFrame:
        """The exogenous rows covering the horizon after the cutoff."""
        cutoff = latest_known_instant("consumption", issue_date, self.settings)
        end = cutoff + pd.Timedelta(hours=self._horizon_hours)
        window = self._series.loc[(self._series[TS] > cutoff) & (self._series[TS] <= end)]
        return window

    # -- fitting ---------------------------------------------------------
    def fit(self, train: pd.DataFrame, quantiles: Sequence[float]) -> None:
        _quiet_backend()
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MQLoss
        from neuralforecast.models import NHITS

        if self._series is None:
            self._series = last_contiguous_run(series_from_matrix(train))
        self._series, self._interpolated = _repair_gaps(self._series)
        self._horizon_hours = self._needed_horizon(train)

        loss = MQLoss(quantiles=sorted(quantiles))
        self._column_for = {
            quantile: f"{MODEL_ALIAS}{suffix}"
            for quantile, suffix in zip(sorted(quantiles), loss.output_names, strict=True)
        }

        settings = self.settings
        # train is already past trainable_rows, so its last timestamp is the
        # cutoff; the series is cut to the same instant rather than to the
        # fold's calendar date.
        fitting = self._series.loc[self._series[TS] <= pd.Timestamp(train[TS].max())]
        self._fit_rows = len(fitting)
        model = NHITS(
            h=self._horizon_hours,
            input_size=settings.nhits_input_size_hours,
            futr_exog_list=[TEMPERATURE_COLUMN],
            loss=loss,
            max_steps=settings.nhits_max_steps,
            val_check_steps=settings.nhits_val_check_steps,
            early_stop_patience_steps=settings.nhits_early_stop_patience,
            scaler_type="standard",
            random_seed=settings.nhits_random_seed,
            alias=MODEL_ALIAS,
            accelerator="cpu",
            logger=False,
            enable_progress_bar=False,
            enable_checkpointing=False,
            enable_model_summary=False,
        )
        self._nf = NeuralForecast(models=[model], freq="h")
        self._nf.fit(
            _long_frame(fitting, with_target=True),
            val_size=settings.nhits_validation_hours,
            verbose=False,
        )

    # -- prediction ------------------------------------------------------
    def predict(self, features: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        """One prediction per issuance, stitched back into the caller's order.

        The walk-forward hands over a whole fold at once and assigns the
        result positionally, so the frame returned here must keep the input's
        row order exactly. Each issuance is predicted from its own honest
        history rather than from the fold's training cutoff, which would leave
        the network up to a month staler than the gate allows.
        """
        if self._nf is None:
            raise ValueError("predict before fit")
        result = empty_predictions(features.index, quantiles)
        self._served = 0
        self._unservable = {}
        for issue_date, group in features.groupby("issue_date", sort=False):
            frame = self._predict_one(issue_date, group, quantiles)
            if frame is None:
                continue
            for column in result.columns:
                result.loc[group.index, column] = frame[column].to_numpy()
            self._served += 1
        return sort_quantiles(result, quantiles)

    def _predict_one(
        self, issue_date: date, group: pd.DataFrame, quantiles: Sequence[float]
    ) -> pd.DataFrame | None:
        history = self._history(issue_date)
        if len(history) < self.settings.nhits_input_size_hours:
            self._unservable[issue_date] = f"only {len(history)} hours of history"
            return None
        future = self._future(issue_date)
        wanted = pd.DatetimeIndex(group[TS]).tz_convert(None)
        if not set(wanted).issubset(set(pd.DatetimeIndex(future[TS]).tz_convert(None))):
            self._unservable[issue_date] = "horizon does not reach every target hour"
            return None
        raw = self._nf.predict(
            df=_long_frame(history, with_target=True),
            futr_df=_long_frame(future, with_target=False),
            verbose=False,
        )
        indexed = raw.set_index("ds")
        picked = indexed.loc[wanted]
        return pd.DataFrame(
            {
                quantile_column(quantile): picked[self._column_for[quantile]].to_numpy()
                for quantile in sorted(quantiles)
            }
        )

    # -- reporting -------------------------------------------------------
    def detail(self) -> dict[str, object]:
        """What the fold record carries about this fit."""
        return {
            "horizon_hours": self._horizon_hours,
            "input_size_hours": self.settings.nhits_input_size_hours,
            "max_steps": self.settings.nhits_max_steps,
            "series_hours": self._fit_rows,
            "interpolated_hours": self._interpolated,
            "issuances_served": self._served,
            "issuances_unservable": {str(day): reason for day, reason in self._unservable.items()},
        }


__all__ = [
    "MODEL_ALIAS",
    "NHiTSQuantile",
    "last_contiguous_run",
    "series_from_matrix",
]
