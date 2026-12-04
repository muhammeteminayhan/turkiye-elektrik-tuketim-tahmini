"""Tests for the N-HiTS adapter.

The series preparation and the horizon arithmetic are the parts that can be
wrong in a way that quietly damages the comparison, so they are tested without
torch: the adapter imports neuralforecast inside ``fit``, which keeps the
module importable in a CI job that never installs the deep-learning extra.
The one end-to-end test skips when the extra is absent.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from loadforecast.config import get_settings
from loadforecast.features.build import TARGET_COLUMN
from loadforecast.features.cutoff import latest_known_instant, target_hours_utc
from loadforecast.models.nhits import (
    TEMPERATURE_COLUMN,
    NHiTSQuantile,
    last_contiguous_run,
    series_from_matrix,
)

QUANTILES = (0.1, 0.5, 0.9)
FIRST_ISSUE = dt.date(2024, 1, 1)


def _matrix(days: int = 60, skip: set[int] | None = None) -> pd.DataFrame:
    """Issuances whose target hours tile the timeline without overlapping."""
    skip = skip or set()
    rng = np.random.default_rng(3)
    rows = []
    for offset in range(days):
        if offset in skip:
            continue
        issue = FIRST_ISSUE + dt.timedelta(days=offset)
        hours = target_hours_utc(issue)
        local = hours.tz_convert("Europe/Istanbul")
        base = 35000 + 4000 * np.sin(2 * np.pi * local.hour / 24)
        rows.append(
            pd.DataFrame(
                {
                    "ts_utc": hours,
                    "issue_date": issue,
                    "target_date": issue + dt.timedelta(days=1),
                    TEMPERATURE_COLUMN: 12.0 + 6.0 * np.sin(2 * np.pi * offset / 365),
                    TARGET_COLUMN: base + rng.normal(0, 300, len(hours)),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


class TestSeriesFromMatrix:
    def test_each_hour_appears_once(self) -> None:
        series = series_from_matrix(_matrix())
        assert series["ts_utc"].is_unique

    def test_the_result_is_sorted(self) -> None:
        series = series_from_matrix(_matrix())
        assert series["ts_utc"].is_monotonic_increasing

    def test_the_timeline_is_hourly_and_unbroken(self) -> None:
        """The premise of the whole adapter: the issuances tile the hours.

        Each hour is the target of exactly one issuance, so deduplication
        rebuilds the series. If issuances ever overlapped or left holes this
        would fail, and feeding the network a series with an implicit jump is
        exactly the failure that would not announce itself.
        """
        series = series_from_matrix(_matrix())
        steps = pd.DatetimeIndex(series["ts_utc"]).to_series().diff().dropna().unique()
        assert list(steps) == [pd.Timedelta(hours=1)]

    def test_only_the_columns_the_network_needs_survive(self) -> None:
        series = series_from_matrix(_matrix())
        assert list(series.columns) == ["ts_utc", TARGET_COLUMN, TEMPERATURE_COLUMN]


class TestLastContiguousRun:
    def test_an_unbroken_series_is_returned_whole(self) -> None:
        series = series_from_matrix(_matrix())
        assert len(last_contiguous_run(series)) == len(series)

    def test_only_the_stretch_after_the_break_is_kept(self) -> None:
        # Days 20-24 missing, as the real matrix is missing 22 days where the
        # target-day weather never arrived.
        series = series_from_matrix(_matrix(days=60, skip={20, 21, 22, 23, 24}))
        kept = last_contiguous_run(series)
        steps = pd.DatetimeIndex(kept["ts_utc"]).to_series().diff().dropna().unique()
        assert list(steps) == [pd.Timedelta(hours=1)]
        assert len(kept) == 24 * (60 - 25)

    def test_the_kept_stretch_is_the_recent_one(self) -> None:
        series = series_from_matrix(_matrix(days=60, skip={20, 21, 22, 23, 24}))
        kept = last_contiguous_run(series)
        assert kept["ts_utc"].max() == series["ts_utc"].max()


class TestHorizon:
    def test_the_horizon_reaches_the_last_target_hour(self) -> None:
        """Sized from the gate rather than assumed.

        A horizon one hour short would silently drop the last hour of every
        day, and a fixed 24 would miss the gap between the consumption cutoff
        and the start of the target day altogether.
        """
        matrix = _matrix()
        settings = get_settings()
        model = NHiTSQuantile(settings, series=series_from_matrix(matrix))
        horizon = model._needed_horizon(matrix)
        for issue_date, group in matrix.groupby("issue_date"):
            cutoff = latest_known_instant("consumption", issue_date, settings)
            last = pd.Timestamp(group["ts_utc"].max())
            assert cutoff + pd.Timedelta(hours=horizon) >= last

    def test_an_empty_matrix_is_refused(self) -> None:
        model = NHiTSQuantile(get_settings())
        with pytest.raises(ValueError, match="empty matrix"):
            model._needed_horizon(_matrix().iloc[0:0])


class TestHistoryGate:
    def test_history_stops_at_the_cutoff(self) -> None:
        settings = get_settings()
        matrix = _matrix()
        model = NHiTSQuantile(settings, series=series_from_matrix(matrix))
        issue_date = FIRST_ISSUE + dt.timedelta(days=30)
        history = model._history(issue_date)
        cutoff = latest_known_instant("consumption", issue_date, settings)
        assert history["ts_utc"].max() <= cutoff

    def test_history_without_a_series_is_refused(self) -> None:
        model = NHiTSQuantile(get_settings())
        with pytest.raises(ValueError, match="hourly series"):
            model._history(FIRST_ISSUE)

    def test_the_exogenous_window_starts_after_the_cutoff(self) -> None:
        settings = get_settings()
        matrix = _matrix()
        model = NHiTSQuantile(settings, series=series_from_matrix(matrix))
        model._horizon_hours = model._needed_horizon(matrix)
        issue_date = FIRST_ISSUE + dt.timedelta(days=30)
        future = model._future(issue_date)
        cutoff = latest_known_instant("consumption", issue_date, settings)
        assert future["ts_utc"].min() > cutoff
        assert len(future) == model._horizon_hours

    def test_the_two_windows_do_not_overlap(self) -> None:
        settings = get_settings()
        matrix = _matrix()
        model = NHiTSQuantile(settings, series=series_from_matrix(matrix))
        model._horizon_hours = model._needed_horizon(matrix)
        issue_date = FIRST_ISSUE + dt.timedelta(days=30)
        history = set(model._history(issue_date)["ts_utc"])
        future = set(model._future(issue_date)["ts_utc"])
        assert not history & future


class TestPredictBeforeFit:
    def test_predicting_before_fitting_is_refused(self) -> None:
        model = NHiTSQuantile(get_settings())
        with pytest.raises(ValueError, match="predict before fit"):
            model.predict(_matrix().head(24), QUANTILES)


class TestEndToEnd:
    """One real fit, skipped where the deep-learning extra is not installed."""

    def test_a_short_fit_predicts_every_hour_in_order(self) -> None:
        pytest.importorskip("neuralforecast")
        matrix = _matrix(days=90)
        settings = get_settings().model_copy(
            update={
                "nhits_input_size_hours": 48,
                "nhits_max_steps": 2,
                "nhits_validation_hours": 0,
                "nhits_val_check_steps": 1,
                "nhits_early_stop_patience": -1,
            }
        )
        model = NHiTSQuantile(settings, series=series_from_matrix(matrix))
        train = matrix.loc[matrix["issue_date"] < FIRST_ISSUE + dt.timedelta(days=80)]
        model.fit(train, QUANTILES)
        horizon = matrix.loc[matrix["issue_date"] >= FIRST_ISSUE + dt.timedelta(days=80)]
        predictions = model.predict(horizon, QUANTILES)

        assert len(predictions) == len(horizon)
        assert list(predictions.index) == list(horizon.index)
        assert predictions.notna().all().all()
        # sort_quantiles runs inside predict, so the band cannot be crossed.
        assert (predictions["p10"] <= predictions["p50"]).all()
        assert (predictions["p50"] <= predictions["p90"]).all()
        assert model.detail()["horizon_hours"] == model._needed_horizon(train)
