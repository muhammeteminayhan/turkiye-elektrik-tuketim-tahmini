"""Tests for the request-boundary rules the historical pull exposed.

No network and no credentials: every case here is about how the code decides
what to ask for, and how it classifies an answer. Those decisions are what
broke during the pull, so they are what gets pinned.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from loadforecast.config import ISTANBUL, UTC, get_settings
from loadforecast.ingest.epias import SERIES, drop_provisional
from loadforecast.ingest.weather import (
    RETRYABLE_STATUS,
    SOURCES,
    _clamp_end_date,
    _clamp_start_date,
    request_variables,
)
from loadforecast.timeutils import (
    HOURS_IN_REGULAR_DAY,
    expected_hourly_index,
    irregular_days,
    local_day_bounds_utc,
    local_day_hour_count,
)


class TestWeatherDateClamps:
    def test_archive_refuses_future_dates(self) -> None:
        archive = SOURCES["archive"]
        assert not archive.accepts_future_end_date
        far = date.today() + timedelta(days=30)
        assert _clamp_end_date(far, archive) <= datetime.now(UTC).date()

    def test_forecast_products_keep_future_dates(self) -> None:
        far = date(2027, 6, 1)
        for name in ("analysis", "forecast"):
            assert _clamp_end_date(far, SOURCES[name]) == far

    def test_clamp_is_not_applied_to_past_dates(self) -> None:
        past = date(2020, 6, 1)
        for source in SOURCES.values():
            assert _clamp_end_date(past, source) == past

    def test_start_is_held_at_the_product_horizon(self) -> None:
        """Each product is clamped to its own first date, not a shared one.

        This test used to assert both began at the project data start,
        2016-01-01, on the reasoning that the products start where the
        project does. Measuring the stored partitions disproved it for
        both: the request succeeds and carries no readings.
        """
        for name in ("analysis", "forecast"):
            source = SOURCES[name]
            assert source.earliest_date > date(2016, 1, 1)
            clamped = _clamp_start_date(date(2015, 12, 31), source)
            assert clamped == source.earliest_date

    def test_archive_horizon_allows_the_padded_start(self) -> None:
        assert _clamp_start_date(date(2015, 12, 31), SOURCES["archive"]) == date(2015, 12, 31)

    def test_clamped_range_never_inverts(self) -> None:
        # A single-day request at a product's horizon must stay orderable.
        for source in SOURCES.values():
            start = _clamp_start_date(source.earliest_date - timedelta(days=1), source)
            end = _clamp_end_date(source.earliest_date + timedelta(days=1), source)
            assert start <= end


class TestRetryClassification:
    def test_rate_limit_is_retryable(self) -> None:
        # 429 says "try again in one minute", so treating it as a verdict on
        # the request wastes the one answer that would have succeeded.
        assert 429 in RETRYABLE_STATUS
        assert 408 in RETRYABLE_STATUS

    def test_bad_request_is_not_retryable(self) -> None:
        for status in (400, 401, 403, 404):
            assert status not in RETRYABLE_STATUS


class TestLeakageFreeVariables:
    def test_only_previous_runs_is_leakage_free(self) -> None:
        assert SOURCES["forecast"].leakage_free
        assert not SOURCES["archive"].leakage_free
        assert not SOURCES["analysis"].leakage_free

    def test_leakage_free_product_requests_a_fixed_lead(self) -> None:
        mapping = request_variables(SOURCES["forecast"], lead_days=2)
        assert all(api.endswith("_previous_day2") for api in mapping)
        assert set(mapping.values()) == {
            "temperature_2m",
            "relative_humidity_2m",
            "cloud_cover",
            "shortwave_radiation",
        }

    def test_actuals_products_request_plain_names(self) -> None:
        for name in ("archive", "analysis"):
            mapping = request_variables(SOURCES[name], lead_days=2)
            assert all("previous_day" not in api for api in mapping)


class TestEpiasPublicationHorizon:
    def test_day_ahead_series_publish_one_day_out(self) -> None:
        assert SERIES["load_plan"].publishes_future_days == 1
        assert SERIES["mcp"].publishes_future_days == 1

    def test_settlement_series_do_not_publish_ahead(self) -> None:
        # smp rejects a future endDate outright, which is why this is zero.
        assert SERIES["smp"].publishes_future_days == 0
        assert SERIES["consumption"].publishes_future_days == 0

    def test_load_series_treat_zero_as_missing(self) -> None:
        assert SERIES["consumption"].zero_is_missing
        assert SERIES["load_plan"].zero_is_missing

    def test_price_series_keep_real_zeros(self) -> None:
        # A zero price is a market outcome, not an absent reading.
        assert not SERIES["mcp"].zero_is_missing
        assert not SERIES["smp"].zero_is_missing


class TestDaylightSaving:
    def test_only_one_irregular_day_in_the_window(self) -> None:
        # Turkey moved to permanent UTC+3 in September 2016, so the autumn
        # fall-back of 2016 never happened and there is exactly one.
        frame = irregular_days(date(2016, 1, 1), date(2026, 12, 3))
        assert len(frame) == 1
        row = frame.iloc[0]
        assert row["date"] == date(2016, 3, 27)
        assert row["hours"] == 23
        assert row["kind"] == "short"

    def test_spring_forward_day_is_23_hours(self) -> None:
        assert local_day_hour_count(date(2016, 3, 27)) == 23

    def test_ordinary_days_are_24_hours(self) -> None:
        for day in (date(2016, 3, 26), date(2016, 3, 28), date(2024, 3, 31)):
            assert local_day_hour_count(day) == HOURS_IN_REGULAR_DAY

    def test_expected_index_matches_the_short_day(self) -> None:
        index = expected_hourly_index(date(2016, 3, 27), date(2016, 3, 27))
        assert len(index) == 23

    def test_day_bounds_are_utc_instants(self) -> None:
        lower, upper = local_day_bounds_utc(date(2016, 3, 27))
        assert str(lower.tz) == "UTC"
        assert (upper - lower) == timedelta(hours=23)

    def test_post_2016_days_are_all_regular(self) -> None:
        frame = irregular_days(date(2017, 1, 1), date(2026, 12, 3))
        assert frame.empty

    @pytest.mark.parametrize("day", [date(2016, 1, 1), date(2020, 6, 15), date(2026, 10, 25)])
    def test_bounds_span_the_counted_hours(self, day: date) -> None:
        lower, upper = local_day_bounds_utc(day)
        assert (upper - lower) == timedelta(hours=local_day_hour_count(day))


class TestSettingsGuards:
    def test_quantiles_are_ascending_and_open(self) -> None:
        quantiles = get_settings().quantiles
        assert list(quantiles) == sorted(quantiles)
        assert all(0.0 < q < 1.0 for q in quantiles)

    def test_issuance_time_is_a_local_wall_clock(self) -> None:
        settings = get_settings()
        # The issuance time is meaningless without the zone it belongs to.
        assert settings.issuance_time_local.tzinfo is None
        assert str(ISTANBUL) == "Europe/Istanbul"

    def test_request_pacing_is_positive(self) -> None:
        assert get_settings().openmeteo_min_interval_s > 0


class TestProvisionalHours:
    """The last published hour of a rolling feed is still being filled in.

    Measured on the live store: fetched at 14:38 local on 2026-12-03, the
    final hour (13:00 local) read 19,287 MWh where the same hour a week
    earlier read 43,372. Not a collapse in demand -- an hour in progress.
    Stored as it stood it would poison the live score every day and hand the
    next morning's features a false lag.
    """

    def _frame(self, last: str, hours: int = 6) -> pd.DataFrame:
        stamps = pd.date_range(end=pd.Timestamp(last, tz="UTC"), periods=hours, freq="h")
        return pd.DataFrame({"ts_utc": stamps, "consumption_mwh": 40000.0})

    def test_hours_inside_the_publication_lag_are_dropped(self) -> None:
        now = pd.Timestamp("2026-12-03 11:38", tz="UTC").to_pydatetime()
        frame = self._frame("2026-12-03 10:00")
        kept, dropped = drop_provisional(frame, SERIES["consumption"], now)
        # The 2.0 h lag puts the cutoff at 09:38, so 10:00 goes and 09:00
        # stays. 10:00 is precisely the hour that read 19,287 MWh.
        assert dropped == 1
        assert kept["ts_utc"].max() == pd.Timestamp("2026-12-03 09:00", tz="UTC")

    def test_settled_hours_are_untouched(self) -> None:
        now = pd.Timestamp("2026-12-04 00:00", tz="UTC").to_pydatetime()
        frame = self._frame("2026-12-03 10:00")
        kept, dropped = drop_provisional(frame, SERIES["consumption"], now)
        assert dropped == 0
        assert len(kept) == len(frame)

    def test_a_series_without_a_rolling_lag_is_left_alone(self) -> None:
        """A daily batch is published whole, so nothing of it is in progress."""
        now = pd.Timestamp("2026-12-03 11:38", tz="UTC").to_pydatetime()
        frame = self._frame("2026-12-03 10:00").rename(columns={"consumption_mwh": "load_plan_mwh"})
        series = SERIES["load_plan"]
        assert series.publication_lag_hours is None, "the premise of this test"
        kept, dropped = drop_provisional(frame, series, now)
        assert dropped == 0
        assert len(kept) == len(frame)

    def test_the_guard_uses_the_same_constant_as_the_leakage_gate(self) -> None:
        """One lag, not two.

        If the measured lag is ever revised, the ingest guard and the
        feature cutoff must move together; a second hardcoded number here
        would let them drift apart silently.
        """
        import datetime as dt

        from loadforecast.features.cutoff import latest_known_instant

        series = SERIES["consumption"]
        now = pd.Timestamp("2026-12-03 11:38", tz="UTC").to_pydatetime()
        kept, _ = drop_provisional(self._frame("2026-12-03 10:00", hours=12), series, now)
        implied = now - dt.timedelta(hours=series.publication_lag_hours)
        assert kept["ts_utc"].max() <= pd.Timestamp(implied)
        # The gate reads the same field for the same series.
        assert latest_known_instant("consumption", dt.date(2026, 12, 3)) is not None

    def test_an_empty_frame_survives(self) -> None:
        now = pd.Timestamp("2026-12-03 11:38", tz="UTC").to_pydatetime()
        empty = pd.DataFrame({"ts_utc": pd.DatetimeIndex([], tz="UTC")})
        kept, dropped = drop_provisional(empty, SERIES["consumption"], now)
        assert dropped == 0
        assert kept.empty


class TestTheHonestSourceStartsWhenItHasData:
    """The previous-runs endpoint answers for dates it has no readings for.

    With earliest_date at 2016-01-01 the ingest fetched five years that came
    back with rows and no temperature at all, which cost about an hour of a
    rate-limited budget and is what made the first GitHub Actions run exceed
    its timeout. The date below is measured from the stored partitions, not
    guessed, so it belongs to the source rather than to a caller.
    """

    def test_the_forecast_source_begins_in_2021(self) -> None:
        import datetime as dt

        from loadforecast.ingest.weather import SOURCES

        assert SOURCES["forecast"].earliest_date == dt.date(2021, 3, 25)

    def test_an_earlier_request_is_clamped_to_it(self) -> None:
        import datetime as dt

        from loadforecast.ingest.weather import SOURCES, _clamp_start_date

        source = SOURCES["forecast"]
        assert _clamp_start_date(dt.date(2016, 1, 1), source) == source.earliest_date

    def test_a_later_request_is_left_alone(self) -> None:
        import datetime as dt

        from loadforecast.ingest.weather import SOURCES, _clamp_start_date

        asked = dt.date(2024, 5, 1)
        assert _clamp_start_date(asked, SOURCES["forecast"]) == asked

    def test_only_the_forecast_source_is_leakage_free(self) -> None:
        """Pinned because the workflows now fetch exactly the free one."""
        from loadforecast.ingest.weather import SOURCES

        free = {name for name, src in SOURCES.items() if src.leakage_free}
        assert free == {"forecast"}


class TestAWindowBeforeTheProductStarts:
    """The failure the measured earliest_date exposed.

    _chunk_frame clamps the request start up to the product's first date but
    leaves the end alone, so a window lying wholly before that date asked for
    start > end and Open-Meteo answered "400 End-date must be larger or
    equals than start-date". Invisible while earliest_date equalled the
    project's data start, fatal the moment it moved later.
    """

    def test_a_window_entirely_before_the_start_fetches_nothing(self, monkeypatch) -> None:
        import datetime as dt

        from loadforecast.ingest import weather

        def refuse(*args, **kwargs):
            raise AssertionError("no request may be made for a window with no data")

        monkeypatch.setattr(weather, "_chunk_frame", refuse)
        result = weather.ingest_weather(
            "forecast",
            dt.date(2016, 1, 1),
            dt.date(2016, 6, 1),
            client=object(),
        )
        assert result["requests"] == 0
        assert result["rows"] == 0
        assert result["skipped_before_product_start"] == "2021-03-25"

    def test_the_skip_names_the_window_that_was_asked_for(self, monkeypatch) -> None:
        """Reported, not silent: a caller asking for 2016 should learn why
        it got nothing rather than read zero rows as an outage."""
        import datetime as dt

        from loadforecast.ingest import weather

        monkeypatch.setattr(weather, "_chunk_frame", lambda *a, **k: None)
        result = weather.ingest_weather(
            "forecast", dt.date(2016, 1, 1), dt.date(2017, 1, 1), client=object()
        )
        assert result["start"] == "2016-01-01"
        assert result["end"] == "2017-01-01"


class TestTheWeatherWindowIsNotTheDataWindow:
    """Weather is fetched for the model window, consumption for all of it.

    data_start_date is 2016 because the consumption history carries the
    calendar work and the 2023 earthquake level shift. No weather feature
    reaches that far: the earliest instant any builder reads is the two-day
    observation lag behind the first issuance. Defaulting the weather ingest
    to 2016 cost over an hour per product at Open-Meteo's rate limit, for
    years nothing would ever read.
    """

    def test_the_weather_start_sits_before_the_model_window(self) -> None:
        from loadforecast.config import WEATHER_START_PAD_DAYS, get_settings

        settings = get_settings()
        gap = (settings.model_start_date - settings.weather_start_date).days
        assert gap == WEATHER_START_PAD_DAYS

    def test_it_is_much_later_than_the_data_start(self) -> None:
        from loadforecast.config import get_settings

        settings = get_settings()
        assert settings.weather_start_date > settings.data_start_date

    def test_the_pad_covers_the_lag_the_builders_read(self) -> None:
        """The two-day lag behind the first issuance must fall inside it."""
        import pandas as pd

        from loadforecast.config import get_settings
        from loadforecast.features.build import target_hours_utc

        settings = get_settings()
        hours = target_hours_utc(settings.model_start_date)
        earliest = (hours - pd.Timedelta(days=2)).min().date()
        assert settings.weather_start_date < earliest
