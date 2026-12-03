"""Tests for the request-boundary rules the historical pull exposed.

No network and no credentials: every case here is about how the code decides
what to ask for, and how it classifies an answer. Those decisions are what
broke during the pull, so they are what gets pinned.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from loadforecast.config import ISTANBUL, UTC, get_settings
from loadforecast.ingest.epias import SERIES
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
        # The forecast products begin exactly at the project's data start, so
        # the leading pad would ask for a day they do not have.
        for name in ("analysis", "forecast"):
            source = SOURCES[name]
            assert source.earliest_date == date(2016, 1, 1)
            assert _clamp_start_date(date(2015, 12, 31), source) == date(2016, 1, 1)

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
