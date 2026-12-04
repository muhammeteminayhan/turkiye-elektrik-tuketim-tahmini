"""Tests for publishing a forecast and scoring the published ones.

Synthetic inputs throughout: no network, no credentials, no data directory.
The properties worth pinning are that a published file records what was
claimed and when, that scoring touches only hours whose outcome has arrived,
and that the unresolved hours are counted rather than dropped -- a live
score that quietly ignored them would improve every time publishing failed.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from loadforecast.config import ISTANBUL, get_settings
from loadforecast.features import build
from loadforecast.features.build import FeatureInputs, attach_target, build_matrix, issuance_dates
from loadforecast.live import evaluate as live_evaluate
from loadforecast.live import forecast as live_forecast

ISSUE = dt.date(2024, 6, 15)


def _settings():
    return get_settings().model_copy(update={"model_start_date": dt.date(2024, 1, 2)})


@pytest.fixture
def inputs() -> FeatureInputs:
    index = pd.date_range(
        pd.Timestamp(dt.date(2024, 1, 1), tz="UTC"),
        pd.Timestamp(dt.date(2024, 12, 31), tz="UTC"),
        freq="h",
    )
    local_hour = index.tz_convert(ISTANBUL).hour
    consumption = pd.Series(
        30000.0 + 5000.0 * np.sin(2 * np.pi * local_hour / 24) + np.arange(len(index)) * 0.1,
        index=index,
        name="consumption_mwh",
    )
    temperature = pd.Series(
        15.0 + 10.0 * np.sin(2 * np.pi * np.arange(len(index)) / (24 * 365)),
        index=index,
        name="temperature_2m",
    )
    return FeatureInputs(
        consumption=consumption,
        forecast_temperature=temperature,
        archive_temperature=temperature + 0.25,
        calendar=build.load_calendar(),
    )


@pytest.fixture
def history(inputs: FeatureInputs) -> pd.DataFrame:
    settings = _settings()
    days = issuance_dates(settings.model_start_date, ISSUE, settings)
    matrix, _ = build_matrix(days, inputs, settings)
    return attach_target(matrix, inputs.consumption)


class TestProduce:
    def test_a_forecast_covers_the_whole_target_day(self, inputs, history) -> None:
        result = live_forecast.produce(ISSUE, settings=_settings(), inputs=inputs, history=history)
        assert len(result.frame) == 24
        assert result.target_date == ISSUE + dt.timedelta(days=1)

    def test_the_band_is_ordered(self, inputs, history) -> None:
        frame = live_forecast.produce(
            ISSUE, settings=_settings(), inputs=inputs, history=history
        ).frame
        assert (frame["p10"] <= frame["p50"]).all()
        assert (frame["p50"] <= frame["p90"]).all()

    def test_the_stored_frame_carries_no_features(self, inputs, history) -> None:
        """The file is a record of a claim, not a copy of the matrix.

        Shipping the features would put every lag of realised consumption in
        a committed file, which is both data redistribution and noise.
        """
        frame = live_forecast.produce(
            ISSUE, settings=_settings(), inputs=inputs, history=history
        ).frame
        assert not [column for column in frame.columns if column.startswith("load_")]
        assert "target_mwh" not in frame.columns

    def test_training_stops_at_the_gate(self, inputs, history) -> None:
        """The live path must not learn from a label the backtest refused."""
        detail = live_forecast.produce(
            ISSUE, settings=_settings(), inputs=inputs, history=history
        ).detail
        assert detail["train_days"] < len(history["issue_date"].unique())

    def test_an_empty_history_is_refused(self, inputs, history) -> None:
        with pytest.raises(live_forecast.ForecastUnavailableError, match="no trainable rows"):
            live_forecast.produce(
                ISSUE, settings=_settings(), inputs=inputs, history=history.iloc[0:0]
            )


class TestWriteAndLoad:
    def test_the_file_is_named_for_the_issuance(self, tmp_path, inputs, history) -> None:
        result = live_forecast.produce(ISSUE, settings=_settings(), inputs=inputs, history=history)
        path = live_forecast.write(result, root=tmp_path)
        assert path.name == f"{ISSUE.isoformat()}.csv"

    def test_the_note_records_how_the_claim_was_made(self, tmp_path, inputs, history) -> None:
        result = live_forecast.produce(ISSUE, settings=_settings(), inputs=inputs, history=history)
        path = live_forecast.write(result, root=tmp_path)
        note = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert note["issue_date"] == ISSUE.isoformat()
        assert note["train_days"] > 0
        assert "quantile_shifts_mwh" in note

    def test_a_round_trip_keeps_the_instants(self, tmp_path, inputs, history) -> None:
        result = live_forecast.produce(ISSUE, settings=_settings(), inputs=inputs, history=history)
        live_forecast.write(result, root=tmp_path)
        loaded = live_forecast.load(ISSUE, root=tmp_path)
        assert loaded["ts_utc"].dt.tz is not None
        assert list(loaded["ts_utc"]) == list(result.frame["ts_utc"])

    def test_a_missing_forecast_says_so(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="no stored forecast"):
            live_forecast.load(ISSUE, root=tmp_path)

    def test_load_all_on_an_empty_folder_is_empty_not_an_error(self, tmp_path) -> None:
        assert live_forecast.load_all(root=tmp_path).empty


def _published(hours: int = 48) -> pd.DataFrame:
    index = pd.date_range("2024-06-16", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    centre = 34000 + rng.normal(0, 200, hours)
    return pd.DataFrame(
        {
            "ts_utc": index,
            "issue_date": [stamp.date() - dt.timedelta(days=1) for stamp in index],
            "target_date": [stamp.date() for stamp in index],
            "p10": centre - 1200,
            "p50": centre,
            "p90": centre + 1200,
        }
    )


class TestLiveScore:
    def test_nothing_published_is_reported_as_such(self) -> None:
        report = live_evaluate.measure(forecasts=pd.DataFrame())
        assert report["status"] == "no forecasts published yet"
        assert report["scored_hours"] == 0

    def test_only_resolved_hours_are_scored(self) -> None:
        published = _published(48)
        # Outcomes for the first day only, as on the morning after.
        outcomes = pd.Series(
            published["p50"].to_numpy()[:24] + 150,
            index=pd.DatetimeIndex(published["ts_utc"][:24]),
        )
        joined = live_evaluate.attach_outcomes(published, outcomes)
        assert joined["target_mwh"].notna().sum() == 24

    def test_the_unresolved_hours_are_counted_not_dropped(self, monkeypatch) -> None:
        published = _published(48)
        outcomes = pd.Series(
            published["p50"].to_numpy()[:24] + 150,
            index=pd.DatetimeIndex(published["ts_utc"][:24]),
        )
        monkeypatch.setattr(live_evaluate, "_load_series", lambda root=None: (outcomes, None))
        report = live_evaluate.measure(forecasts=published)
        assert report["scored_hours"] == 24
        assert report["awaiting_outcome_hours"] == 24
        assert report["status"] == "scored"

    def test_published_but_unresolved_is_distinguished_from_unpublished(self, monkeypatch) -> None:
        """Two different states that must not report the same way.

        "Nothing published" is a pipeline failure; "published, waiting for
        the outcome" is the normal state every morning. Collapsing them would
        hide the first behind the second.
        """
        published = _published(24)
        empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
        monkeypatch.setattr(live_evaluate, "_load_series", lambda root=None: (empty, None))
        report = live_evaluate.measure(forecasts=published)
        assert report["status"] == "published, but no outcome has arrived yet"
        assert report["published_hours"] == 24
        assert report["scored_hours"] == 0

    def test_the_official_comparison_appears_when_the_plan_is_stored(self, monkeypatch) -> None:
        published = _published(24)
        stamps = pd.DatetimeIndex(published["ts_utc"])
        outcomes = pd.Series(published["p50"].to_numpy() + 150, index=stamps)
        official = pd.Series(published["p50"].to_numpy() + 600, index=stamps)
        monkeypatch.setattr(live_evaluate, "_load_series", lambda root=None: (outcomes, official))
        report = live_evaluate.measure(forecasts=published)
        assert "vs_official" in report
        assert report["by_day"][0]["official_mape_pct"] > report["by_day"][0]["mape_pct"]

    def test_the_report_lands_where_the_readme_looks(self, tmp_path) -> None:
        path = live_evaluate.write_report({"status": "stub"}, root=tmp_path)
        assert path.name == live_evaluate.REPORT_FILENAME
        assert json.loads(path.read_text(encoding="utf-8"))["status"] == "stub"
