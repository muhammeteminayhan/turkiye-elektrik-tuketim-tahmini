"""Tests for the feature matrix.

Everything here runs on synthetic inputs. That is deliberate: these tests
must pass in CI, where there are no credentials and no ``data/`` directory,
and a test that silently skips when the parquet files are absent would be
worse than no test at all.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from loadforecast.config import ISTANBUL, get_settings
from loadforecast.features import build
from loadforecast.features.build import (
    ID_COLUMNS,
    TARGET_COLUMN,
    FeatureGapError,
    FeatureInputs,
    attach_target,
    build_features,
    build_matrix,
    calendar_block,
    feature_columns,
    issuance_dates,
    load_lag_block,
    national_series,
    weather_block,
)
from loadforecast.features.cutoff import LeakageError, target_hours_utc
from loadforecast.ingest.storage import write_series
from loadforecast.ingest.weights import load_weights
from loadforecast.reporting import features as report_features

ISSUE = dt.date(2024, 6, 15)
PROVINCE_NAMES = ("Istanbul", "Ankara", "Izmir")


def _relaxed_settings():
    """Settings whose model start sits inside the synthetic 2024 window."""
    return get_settings().model_copy(update={"model_start_date": dt.date(2024, 1, 2)})


def _hours(start: dt.date, end: dt.date) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), freq="h")


def _weights() -> pd.Series:
    return pd.Series([0.5, 0.3, 0.2], index=list(PROVINCE_NAMES), name="weight")


def _province_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    rows = [
        {"ts_utc": stamp, "province": name, "temperature_2m": 10.0 + offset}
        for stamp in index
        for offset, name in enumerate(PROVINCE_NAMES)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def inputs() -> FeatureInputs:
    """Synthetic inputs wide enough for a 21-day lag and a 2-day lead."""
    index = _hours(dt.date(2024, 1, 1), dt.date(2024, 12, 31))
    # A load shape with a daily cycle, so lag columns are distinguishable
    # from one another rather than all equal.
    local_hour = index.tz_convert(ISTANBUL).hour
    consumption = pd.Series(
        30000.0 + 5000.0 * np.sin(2 * np.pi * local_hour / 24) + np.arange(len(index)),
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


class TestNationalSeries:
    def test_weighted_mean_is_the_weighted_mean(self) -> None:
        index = _hours(dt.date(2024, 6, 1), dt.date(2024, 6, 1))
        result = national_series(_province_frame(index), weights=_weights())
        # 10.0*0.5 + 11.0*0.3 + 12.0*0.2 = 10.7
        assert result.iloc[0] == pytest.approx(10.7)

    def test_an_hour_missing_a_province_is_dropped_not_renormalised(self) -> None:
        index = _hours(dt.date(2024, 6, 1), dt.date(2024, 6, 2))
        frame = _province_frame(index)
        victim = (frame["province"] == "Istanbul") & (frame["ts_utc"] == index[5])
        frame.loc[victim, "temperature_2m"] = np.nan
        result = national_series(frame, weights=_weights())
        assert pd.isna(result.loc[index[5]])
        # Renormalising over Ankara and Izmir would have produced 11.4; the
        # point of the NaN is that the heaviest province cannot be papered
        # over by the others.
        assert result.drop(index[5]).notna().all()

    def test_a_province_absent_entirely_is_an_error(self) -> None:
        index = _hours(dt.date(2024, 6, 1), dt.date(2024, 6, 1))
        frame = _province_frame(index)
        frame = frame.loc[frame["province"] != "Izmir"]
        with pytest.raises(FeatureGapError, match="Izmir"):
            national_series(frame, weights=_weights())

    def test_empty_input_gives_an_empty_series(self) -> None:
        assert national_series(pd.DataFrame(), weights=_weights()).empty


class TestCalendarBlock:
    def test_one_row_per_local_hour_in_order(self) -> None:
        frame = calendar_block(ISSUE)
        assert list(frame["hour_local"]) == list(range(24))
        assert frame["ts_utc"].is_monotonic_increasing

    def test_cyclical_encoding_wraps(self) -> None:
        frame = calendar_block(ISSUE)
        first, last = frame.iloc[0], frame.iloc[-1]
        # Hour 0 and hour 23 must be near neighbours on the circle, which is
        # the whole reason for encoding them this way.
        distance = np.hypot(
            first["hour_sin"] - last["hour_sin"], first["hour_cos"] - last["hour_cos"]
        )
        assert distance < 0.3

    def test_a_known_holiday_is_flagged(self) -> None:
        # 2024-04-10 was the first day of Ramazan Bayrami; the issuance that
        # targets it is the day before.
        frame = calendar_block(dt.date(2024, 4, 9))
        assert bool(frame["is_holiday"].iloc[0]) is True

    def test_an_ordinary_day_is_not_flagged(self) -> None:
        frame = calendar_block(dt.date(2024, 6, 11))
        assert bool(frame["is_holiday"].iloc[0]) is False

    def test_break_flags_are_present(self) -> None:
        frame = calendar_block(ISSUE)
        for name in ("is_pandemic", "is_full_lockdown", "is_post_earthquake"):
            assert name in frame.columns


class TestGateIsLoadBearing:
    """The gate must reject a lag that is too short, not merely exist."""

    def test_a_twenty_four_hour_load_lag_is_refused(
        self, inputs: FeatureInputs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # One day is the trap the module docstring describes: available for
        # the early target hours, unpublished for the late ones.
        monkeypatch.setattr(build, "LOAD_LAG_DAYS", (1,))
        with pytest.raises(LeakageError):
            load_lag_block(inputs.consumption, ISSUE)

    def test_the_configured_lags_are_accepted(self, inputs: FeatureInputs) -> None:
        frame = load_lag_block(inputs.consumption, ISSUE)
        assert f"load_lag_{min(build.LOAD_LAG_DAYS)}d" in frame.columns
        assert frame.notna().all().all()

    def test_every_configured_lag_clears_the_cutoff(self) -> None:
        # Proved by arithmetic over the whole target day rather than by one
        # sampled hour: the late hours are the ones that fail.
        hours = target_hours_utc(ISSUE)
        cutoff = build.latest_known_instant("consumption", ISSUE)
        for days in build.LOAD_LAG_DAYS:
            assert (hours - pd.Timedelta(days=days)).max() <= cutoff

    def test_window_aggregates_never_reach_past_the_cutoff(self, inputs: FeatureInputs) -> None:
        cutoff = build.latest_known_instant("consumption", ISSUE)
        frame = load_lag_block(inputs.consumption, ISSUE)
        visible = inputs.consumption.loc[inputs.consumption.index <= cutoff]
        # The 168-hour maximum must not exceed the largest value that was
        # actually published, which it would if the window ran forwards.
        assert frame["load_max_168h"].iloc[0] <= float(visible.max())


class TestWeatherBlock:
    def test_target_day_temperature_comes_through(self, inputs: FeatureInputs) -> None:
        frame = weather_block(inputs.forecast_temperature, inputs.archive_temperature, ISSUE)
        assert len(frame) == 24
        assert frame["fc_temperature"].notna().all()

    def test_degree_hours_are_one_sided(self, inputs: FeatureInputs) -> None:
        frame = weather_block(inputs.forecast_temperature, inputs.archive_temperature, ISSUE)
        assert (frame["fc_hdd"] >= 0).all()
        assert (frame["fc_cdd"] >= 0).all()
        # Below the heating base and above the cooling base cannot both bind.
        assert not ((frame["fc_hdd"] > 0) & (frame["fc_cdd"] > 0)).any()

    def test_a_missing_target_hour_is_a_gap_not_a_fallback(self, inputs: FeatureInputs) -> None:
        holed = inputs.forecast_temperature.copy()
        holed.loc[target_hours_utc(ISSUE)[7]] = np.nan
        with pytest.raises(FeatureGapError, match="missing 1 of 24"):
            weather_block(holed, inputs.archive_temperature, ISSUE)

    def test_the_archive_lag_is_two_days(self, inputs: FeatureInputs) -> None:
        frame = weather_block(inputs.forecast_temperature, inputs.archive_temperature, ISSUE)
        expected = inputs.archive_temperature.reindex(
            pd.DatetimeIndex(target_hours_utc(ISSUE) - pd.Timedelta(days=2))
        )
        assert frame["obs_temp_lag_2d"].to_numpy() == pytest.approx(expected.to_numpy())


class TestBuildFeatures:
    def test_shape_and_identifiers(self, inputs: FeatureInputs) -> None:
        frame = build_features(ISSUE, inputs)
        assert len(frame) == 24
        assert frame["issue_date"].eq(ISSUE).all()
        assert frame["target_date"].eq(ISSUE + dt.timedelta(days=1)).all()

    def test_no_feature_is_null(self, inputs: FeatureInputs) -> None:
        frame = build_features(ISSUE, inputs)
        assert frame[feature_columns(frame)].notna().all().all()

    def test_before_the_model_start_is_refused(self, inputs: FeatureInputs) -> None:
        settings = get_settings()
        earlier = settings.model_start_date - dt.timedelta(days=1)
        with pytest.raises(FeatureGapError, match="model_start_date"):
            build_features(earlier, inputs, settings)

    def test_feature_columns_exclude_identifiers_and_target(self, inputs: FeatureInputs) -> None:
        frame = attach_target(build_features(ISSUE, inputs), inputs.consumption)
        columns = feature_columns(frame)
        assert not set(columns) & set(ID_COLUMNS)
        assert TARGET_COLUMN not in columns


class TestBuildMatrix:
    def test_skips_are_returned_not_swallowed(self, inputs: FeatureInputs) -> None:
        holed = inputs.forecast_temperature.copy()
        blind = dt.date(2024, 6, 20)
        holed.loc[target_hours_utc(blind)] = np.nan
        patched = FeatureInputs(
            consumption=inputs.consumption,
            forecast_temperature=holed,
            archive_temperature=inputs.archive_temperature,
            calendar=inputs.calendar,
        )
        matrix, skipped = build_matrix([dt.date(2024, 6, 19), blind, dt.date(2024, 6, 21)], patched)
        assert set(skipped) == {blind}
        assert matrix["issue_date"].nunique() == 2

    def test_all_skipped_gives_an_empty_matrix_with_no_crash(self, inputs: FeatureInputs) -> None:
        settings = get_settings()
        matrix, skipped = build_matrix(
            [settings.model_start_date - dt.timedelta(days=5)], inputs, settings
        )
        assert matrix.empty
        assert len(skipped) == 1

    def test_row_count_is_hours_times_served_days(self, inputs: FeatureInputs) -> None:
        dates = [dt.date(2024, 6, 10) + dt.timedelta(days=n) for n in range(5)]
        matrix, skipped = build_matrix(dates, inputs)
        assert not skipped
        assert len(matrix) == 24 * len(dates)


class TestTargetJoin:
    def test_target_is_realised_consumption(self, inputs: FeatureInputs) -> None:
        frame = attach_target(build_features(ISSUE, inputs), inputs.consumption)
        expected = inputs.consumption.reindex(pd.DatetimeIndex(frame["ts_utc"]))
        assert frame[TARGET_COLUMN].to_numpy() == pytest.approx(expected.to_numpy())

    def test_an_unrealised_hour_is_null_not_filled(self, inputs: FeatureInputs) -> None:
        truncated = inputs.consumption.loc[
            inputs.consumption.index < pd.Timestamp("2024-06-16 12:00", tz="UTC")
        ]
        frame = attach_target(build_features(ISSUE, inputs), truncated)
        assert frame[TARGET_COLUMN].isna().any()


class TestIssuanceDates:
    def test_the_window_is_clamped_to_the_model_start(self) -> None:
        settings = get_settings()
        dates = issuance_dates(dt.date(2016, 1, 1), dt.date(2021, 4, 5), settings)
        assert dates[0] == settings.model_start_date

    def test_the_window_is_inclusive_of_both_ends(self) -> None:
        dates = issuance_dates(dt.date(2024, 5, 1), dt.date(2024, 5, 3))
        assert dates == [
            dt.date(2024, 5, 1),
            dt.date(2024, 5, 2),
            dt.date(2024, 5, 3),
        ]


class TestInputsLoad:
    """The disk wiring: which root, which series name, which column."""

    def _store(self, root) -> None:
        index = _hours(dt.date(2024, 6, 1), dt.date(2024, 6, 30))
        write_series(
            pd.DataFrame({"ts_utc": index, "consumption_mwh": 30000.0}),
            root / "epias",
            "consumption",
        )
        for series in ("forecast", "archive"):
            write_series(
                _province_frame(index),
                root / "weather",
                series,
                key_columns=("ts_utc", "province"),
            )

    def test_reads_the_series_it_expects(self, tmp_path) -> None:
        self._store(tmp_path)
        loaded = FeatureInputs.load(root=tmp_path, weights=_weights())
        # Both endpoints are inclusive: 29 whole days plus the final hour.
        assert len(loaded.consumption) == 24 * 29 + 1
        # The weighted aggregate, not a per-province row, is what lands here.
        assert loaded.forecast_temperature.iloc[0] == pytest.approx(10.7)
        assert loaded.archive_temperature.iloc[0] == pytest.approx(10.7)

    def test_an_empty_store_is_a_clear_error(self, tmp_path) -> None:
        with pytest.raises(FeatureGapError, match="run the ingest"):
            FeatureInputs.load(root=tmp_path, weights=_weights())


class TestFeatureReport:
    """The report is what the README quotes, so it must be honest and JSON."""

    def _measure(self, inputs: FeatureInputs, **kwargs):
        return report_features.measure(
            inputs,
            start=dt.date(2024, 6, 10),
            end=dt.date(2024, 6, 20),
            settings=_relaxed_settings(),
            **kwargs,
        )

    def test_it_serialises_to_json(self, inputs: FeatureInputs) -> None:
        # A stray date or numpy integer here would break the one rule the
        # whole reporting layer exists to keep.
        text = json.dumps(self._measure(inputs), indent=2)
        assert json.loads(text)["issuances"]["served"] == 11

    def test_skipped_days_are_counted_not_hidden(self, inputs: FeatureInputs) -> None:
        holed = inputs.forecast_temperature.copy()
        holed.loc[target_hours_utc(dt.date(2024, 6, 14))] = np.nan
        patched = FeatureInputs(
            consumption=inputs.consumption,
            forecast_temperature=holed,
            archive_temperature=inputs.archive_temperature,
            calendar=inputs.calendar,
        )
        result = self._measure(patched)
        assert result["issuances"]["skipped"] == 1
        assert result["skipped"]["dates"] == ["2024-06-14"]
        assert (
            result["issuances"]["served"] + result["issuances"]["skipped"]
            == (result["issuances"]["requested"])
        )

    def test_a_constant_column_is_reported_as_carrying_no_information(
        self, inputs: FeatureInputs
    ) -> None:
        result = self._measure(inputs)
        # Turkey has been on permanent UTC+3 since September 2016, so every
        # local day in the model window is 24 hours long.
        assert "day_hour_count" in result["features"]["zero_variance"]

    def test_no_feature_is_null_on_a_served_day(self, inputs: FeatureInputs) -> None:
        assert self._measure(inputs)["features"]["null_counts"] == {}

    def test_write_report_round_trips(self, inputs: FeatureInputs, tmp_path) -> None:
        written = report_features.write_report(self._measure(inputs), root=tmp_path)
        assert written.name == report_features.REPORT_FILENAME
        assert json.loads(written.read_text(encoding="utf-8"))["rows"]["total"] == 264

    def test_the_window_never_runs_past_the_forecast_horizon(self, inputs: FeatureInputs) -> None:
        result = report_features.measure(inputs, settings=_relaxed_settings())
        last_issue = dt.date.fromisoformat(result["window"]["last_issue_date"])
        horizon = inputs.forecast_temperature.dropna().index.max()
        # Every hour of the last served target day must be covered by the
        # forecast product; one hour past it and the issuance is unservable.
        assert target_hours_utc(last_issue).max() <= horizon
        assert result["issuances"]["served"] > 0

    def test_an_hour_with_no_weekday_history_is_null_not_a_warning(
        self, inputs: FeatureInputs, recwarn: pytest.WarningsRecorder
    ) -> None:
        # Four weeks before the earliest synthetic hour there is nothing to
        # average, which must come back as NaN without a RuntimeWarning.
        short = inputs.consumption.loc[
            inputs.consumption.index >= pd.Timestamp("2024-06-13", tz="UTC")
        ]
        frame = load_lag_block(short, ISSUE)
        assert frame["load_same_hour_weekly_mean"].isna().all()
        assert not [w for w in recwarn if w.category is RuntimeWarning]

    def test_run_reads_a_store_and_writes_a_report(self, tmp_path) -> None:
        data_root = tmp_path / "data"
        index = _hours(dt.date(2024, 1, 1), dt.date(2024, 3, 1))
        write_series(
            pd.DataFrame({"ts_utc": index, "consumption_mwh": 30000.0}),
            data_root / "epias",
            "consumption",
        )
        # Every province the real weight table names, because ``run`` uses
        # that table rather than a test fixture.
        national = pd.DataFrame(
            {
                "ts_utc": list(index) * len(load_weights()),
                "province": [name for name in load_weights().index for _ in range(len(index))],
                "temperature_2m": 12.0,
            }
        )
        for series in ("forecast", "archive"):
            write_series(
                national,
                data_root / "weather",
                series,
                key_columns=("ts_utc", "province"),
            )
        written = report_features.run(
            root=tmp_path, data_root=data_root, settings=_relaxed_settings()
        )
        report = json.loads(written.read_text(encoding="utf-8"))
        assert report["issuances"]["served"] > 0
        assert report["features"]["count"] > 0
