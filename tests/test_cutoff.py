"""Tests for the leakage gate.

The centrepiece is the sweep over 100 random issuance dates: a day-ahead
model is easy to make look excellent by using a number that did not exist
yet, and the whole point of routing features through one gate is that one
test can cover every one of them.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

import pandas as pd
import pytest

from loadforecast.config import ISTANBUL, UTC, Settings, get_settings
from loadforecast.features.cutoff import (
    TARGET_DAY_SOURCES,
    DailyBatch,
    FixedLeadForecast,
    LeakageError,
    RollingFeed,
    assert_known,
    build_rules,
    issuance_instant,
    known_mask,
    latest_known_instant,
    target_date,
    target_hours_utc,
)
from loadforecast.timeutils import local_day_hour_count

WINDOW_START = date(2016, 1, 1)
WINDOW_END = date(2026, 12, 2)
SWEEP_SIZE = 100
SEED = 20261203


def _sweep_dates() -> list[date]:
    """Deterministic sample of issuance dates spanning the whole record."""
    span = (WINDOW_END - WINDOW_START).days
    rng = random.Random(SEED)
    days = {WINDOW_START + timedelta(days=rng.randrange(span)) for _ in range(SWEEP_SIZE * 2)}
    # Always include the days that have bitten this project before.
    days |= {date(2016, 3, 26), date(2016, 3, 27), date(2016, 3, 28)}
    return sorted(days)[:SWEEP_SIZE]


SWEEP = _sweep_dates()
ACTUAL_SOURCES = tuple(name for name in build_rules() if name not in TARGET_DAY_SOURCES)


class TestRandomIssuanceSweep:
    """The mandatory sweep: 100 issuance dates, every source, every hour."""

    def test_sweep_is_the_promised_size(self) -> None:
        assert len(SWEEP) == SWEEP_SIZE
        assert len(set(SWEEP)) == SWEEP_SIZE

    def test_no_actuals_source_sees_any_target_hour(self) -> None:
        # One assertion covering 100 days x 6 sources x ~24 hours. If a
        # publication rule is ever loosened by accident, this is what fails.
        violations: list[str] = []
        for issue_date in SWEEP:
            hours = target_hours_utc(issue_date)
            for source in ACTUAL_SOURCES:
                cutoff = latest_known_instant(source, issue_date)
                visible = int((hours <= cutoff).sum())
                if visible:
                    violations.append(f"{issue_date} {source}: {visible}/{len(hours)}")
        assert not violations, violations[:10]

    def test_forecast_source_covers_every_target_hour(self) -> None:
        # The mirror image: the gate must not be so strict that the one
        # legitimate target-day source is unusable.
        for issue_date in SWEEP:
            hours = target_hours_utc(issue_date)
            cutoff = latest_known_instant("weather_forecast", issue_date)
            assert int((hours <= cutoff).sum()) == len(hours), issue_date

    def test_consumption_cutoff_always_precedes_issuance(self) -> None:
        for issue_date in SWEEP:
            issued = issuance_instant(issue_date)
            assert latest_known_instant("consumption", issue_date) < issued

    def test_target_day_is_always_the_next_local_day(self) -> None:
        for issue_date in SWEEP:
            assert target_date(issue_date) == issue_date + timedelta(days=1)
            assert len(target_hours_utc(issue_date)) == local_day_hour_count(
                target_date(issue_date)
            )

    def test_target_hours_are_contiguous_utc_instants(self) -> None:
        for issue_date in SWEEP:
            hours = target_hours_utc(issue_date)
            assert str(hours.tz) == "UTC"
            gaps = hours.to_series().diff().dropna().unique()
            assert list(gaps) == [pd.Timedelta(hours=1)], issue_date

    def test_target_hours_start_after_issuance(self) -> None:
        # D+1 begins at 21:00 UTC on D, which is after a 07:00 UTC issuance;
        # if this ever inverts, the target day has been mis-derived.
        for issue_date in SWEEP:
            assert target_hours_utc(issue_date)[0] > issuance_instant(issue_date)


class TestIssuanceInstant:
    def test_is_local_wall_clock_not_utc_arithmetic(self) -> None:
        instant = issuance_instant(date(2026, 6, 15))
        assert instant.tz_convert(ISTANBUL).strftime("%H:%M") == "10:00"

    def test_holds_across_the_2016_offset_change(self) -> None:
        # Turkey was UTC+2 in winter 2016 and UTC+3 afterwards. The issuance
        # time is a wall clock, so both must read 10:00 locally while their
        # UTC instants differ.
        before = issuance_instant(date(2016, 1, 15))
        after = issuance_instant(date(2016, 10, 15))
        assert before.tz_convert(ISTANBUL).strftime("%H:%M") == "10:00"
        assert after.tz_convert(ISTANBUL).strftime("%H:%M") == "10:00"
        assert before.strftime("%H:%M") == "08:00"
        assert after.strftime("%H:%M") == "07:00"


class TestDailyBatchBoundary:
    """The 14:00 batch is the rule most likely to be got wrong."""

    def test_before_publication_only_today_is_known(self) -> None:
        rule = DailyBatch(time(14, 0))
        issued = pd.Timestamp(
            datetime.combine(date(2026, 6, 15), time(13, 59), tzinfo=ISTANBUL)
        ).tz_convert(UTC)
        assert rule.latest_known(issued).tz_convert(ISTANBUL).date() == date(2026, 6, 15)

    def test_at_publication_tomorrow_becomes_known(self) -> None:
        rule = DailyBatch(time(14, 0))
        issued = pd.Timestamp(
            datetime.combine(date(2026, 6, 15), time(14, 0), tzinfo=ISTANBUL)
        ).tz_convert(UTC)
        assert rule.latest_known(issued).tz_convert(ISTANBUL).date() == date(2026, 6, 16)

    def test_market_price_is_not_an_input_at_ten(self) -> None:
        # EPIAS announces the next day's prices at 14:00, after the 12:30 bid
        # deadline, so a 10:00 forecast cannot use them however well they
        # correlate with demand.
        hours = target_hours_utc(date(2026, 6, 15))
        assert int((hours <= latest_known_instant("mcp", date(2026, 6, 15))).sum()) == 0

    def test_a_late_issuance_would_see_the_batch(self) -> None:
        # Guards against the rule being accidentally hard-wired to "never".
        settings = get_settings().model_copy(update={"issuance_time_local": time(15, 0)})
        hours = target_hours_utc(date(2026, 6, 15))
        cutoff = latest_known_instant("mcp", date(2026, 6, 15), settings)
        assert int((hours <= cutoff).sum()) == len(hours)


class TestRuleShapes:
    def test_every_source_has_a_rule(self) -> None:
        rules = build_rules()
        for name in ("consumption", "load_plan", "mcp", "smp"):
            assert name in rules
        for name in ("weather_archive", "weather_analysis", "weather_forecast"):
            assert name in rules

    def test_weather_actuals_are_clamped_to_issuance(self) -> None:
        # Measured hazard: the archive API answers with model output for hours
        # that have not happened. The gate must not trust its range.
        rules = build_rules()
        assert rules["weather_archive"] == RollingFeed(0.0)
        assert rules["weather_analysis"] == RollingFeed(0.0)
        issued = issuance_instant(date(2026, 6, 15))
        assert rules["weather_archive"].latest_known(issued) == issued

    def test_only_the_forecast_product_is_a_fixed_lead(self) -> None:
        rules = build_rules()
        assert isinstance(rules["weather_forecast"], FixedLeadForecast)
        assert rules["weather_forecast"].lead_days == get_settings().weather_lead_days

    def test_unknown_source_is_refused(self) -> None:
        with pytest.raises(KeyError, match="unknown source"):
            latest_known_instant("made_up", date(2026, 6, 15))

    def test_series_without_publication_behaviour_is_refused(self) -> None:
        # A new series added without declaring how it publishes must break the
        # gate loudly rather than default to something permissive.
        from loadforecast.ingest import epias

        silent = epias.EpiasSeries(name="silent", call_key="x", columns={"a": "b"})
        original = dict(epias.SERIES)
        epias.SERIES["silent"] = silent
        try:
            with pytest.raises(ValueError, match="no publication behaviour"):
                build_rules()
        finally:
            epias.SERIES.clear()
            epias.SERIES.update(original)


class TestMaskAndAssertion:
    def _frame(self, issue_date: date) -> pd.DataFrame:
        hours = target_hours_utc(issue_date)
        return pd.DataFrame({"ts_utc": hours})

    def test_mask_splits_at_the_cutoff(self) -> None:
        issue_date = date(2026, 6, 15)
        cutoff = latest_known_instant("consumption", issue_date)
        stamps = pd.DatetimeIndex(
            [cutoff - pd.Timedelta(hours=1), cutoff, cutoff + pd.Timedelta(hours=1)]
        )
        mask = known_mask(stamps, "consumption", issue_date)
        assert list(mask) == [True, True, False]

    def test_assert_known_raises_on_target_day_actuals(self) -> None:
        issue_date = date(2026, 6, 15)
        with pytest.raises(LeakageError, match="newer than"):
            assert_known(self._frame(issue_date), "consumption", issue_date)

    def test_assert_known_passes_for_the_forecast_product(self) -> None:
        issue_date = date(2026, 6, 15)
        assert_known(self._frame(issue_date), "weather_forecast", issue_date)

    def test_assert_known_accepts_an_empty_frame(self) -> None:
        empty = pd.DataFrame({"ts_utc": pd.DatetimeIndex([], tz="UTC")})
        assert_known(empty, "consumption", date(2026, 6, 15))

    def test_error_names_the_first_offender(self) -> None:
        issue_date = date(2026, 6, 15)
        with pytest.raises(LeakageError) as info:
            assert_known(self._frame(issue_date), "consumption", issue_date)
        assert "2026-06-15T21:00:00" in str(info.value)


class TestSettingsSensitivity:
    @pytest.mark.parametrize("lag", [0, 2, 12, 48])
    def test_a_longer_lag_never_reveals_more(self, lag: int) -> None:
        issue_date = date(2026, 6, 15)
        settings: Settings = get_settings().model_copy(update={"data_cutoff_lag_hours": lag})
        # Whatever the configured lag, the target day stays invisible.
        hours = target_hours_utc(issue_date)
        cutoff = latest_known_instant("consumption", issue_date, settings)
        assert int((hours <= cutoff).sum()) == 0

    def test_lead_one_cannot_cover_a_ten_oclock_issuance(self) -> None:
        """Why the configured lead is 2 and not 1.

        ``_previous_day1`` for an hour ``t`` only exists from ``t - 1 day``.
        The last hour of D+1 is 20:00 UTC on D+1, so its one-day-ahead
        forecast appears at 20:00 UTC on D -- thirteen hours after a 07:00
        UTC issuance. Lead 1 therefore covers only the early part of the
        target day, and filling the rest from it would be leakage.
        """
        issue_date = date(2026, 6, 15)
        settings = get_settings().model_copy(update={"weather_lead_days": 1})
        hours = target_hours_utc(issue_date)
        cutoff = latest_known_instant("weather_forecast", issue_date, settings)
        covered = int((hours <= cutoff).sum())
        assert 0 < covered < len(hours)

    def test_configured_and_longer_leads_cover_the_whole_target(self) -> None:
        issue_date = date(2026, 6, 15)
        assert get_settings().weather_lead_days >= 2
        for lead in (2, 3, 4):
            settings = get_settings().model_copy(update={"weather_lead_days": lead})
            hours = target_hours_utc(issue_date)
            cutoff = latest_known_instant("weather_forecast", issue_date, settings)
            assert int((hours <= cutoff).sum()) == len(hours), lead

    def test_lead_two_covers_every_target_day_in_the_sweep(self) -> None:
        # Including the 23-hour DST day, where the hour count differs.
        for issue_date in SWEEP:
            hours = target_hours_utc(issue_date)
            cutoff = latest_known_instant("weather_forecast", issue_date)
            assert int((hours <= cutoff).sum()) == len(hours), issue_date
