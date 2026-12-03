"""Tests for the Turkish calendar: holidays, administrative leave, breaks.

These run without network access or credentials. The reference CSV is read
from the repository, because its contents are a deliberate, sourced artifact
and a regression in it is exactly what should fail a build.
"""

from __future__ import annotations

from datetime import date

import pytest

from loadforecast.calendar.administrative import ADMINISTRATIVE_LEAVE, DERIVED
from loadforecast.calendar.breaks import (
    BREAKS,
    EARTHQUAKE_ACUTE_DAYS,
    MODELLING_CHOICE,
    SOURCED,
    break_flags,
    breaks_for,
)
from loadforecast.calendar.holidays import (
    CATEGORIES,
    TYPE_ADMIN_LEAVE,
    TYPE_EVE_HALF,
    Holiday,
    build_calendar,
    daily_calendar_features,
    holiday_blocks,
    library_holidays,
    load_calendar,
    ramadan_windows,
)


class TestLibraryCoverage:
    """The library is the base layer, so its behaviour is pinned here."""

    def test_half_day_category_is_requested(self) -> None:
        # Dropping half_day is the classic way to mis-handle bayram eves.
        assert "half_day" in CATEGORIES
        assert "public" in CATEGORIES

    def test_bayram_eves_are_half_days(self) -> None:
        entries = {entry.date: entry for entry in library_holidays([2024])}
        for eve in (date(2024, 4, 9), date(2024, 6, 15), date(2024, 10, 28)):
            assert entries[eve].is_half_day, f"{eve} yarim gun olmali"
            assert entries[eve].type == TYPE_EVE_HALF

    def test_religious_holidays_move_with_the_lunar_year(self) -> None:
        first = {entry.date for entry in library_holidays([2016])}
        later = {entry.date for entry in library_holidays([2027])}
        assert date(2016, 7, 5) in first
        assert date(2027, 3, 9) in later

    def test_fixed_holidays_present_every_year(self) -> None:
        for year in range(2016, 2028):
            days = {entry.date for entry in library_holidays([year])}
            for month, day in ((1, 1), (4, 23), (5, 1), (8, 30), (10, 29)):
                assert date(year, month, day) in days


class TestAdministrativeLeave:
    def test_every_entry_carries_a_source(self) -> None:
        for entry in ADMINISTRATIVE_LEAVE:
            assert entry.source_url.startswith("https://"), entry
            assert entry.type == TYPE_ADMIN_LEAVE

    def test_derived_entries_say_so(self) -> None:
        # A date inferred from "the three days after the bayram" must not be
        # presented as though the source named it.
        derived = [e for e in ADMINISTRATIVE_LEAVE if e.name == DERIVED]
        assert {e.date for e in derived} == {
            date(2024, 6, 20),
            date(2024, 6, 21),
            date(2025, 4, 2),
            date(2025, 4, 3),
            date(2025, 4, 4),
        }

    def test_entries_are_unique_and_ordered(self) -> None:
        days = [entry.date for entry in ADMINISTRATIVE_LEAVE]
        assert days == sorted(days)
        assert len(days) == len(set(days))

    def test_no_entry_lands_on_a_weekend(self) -> None:
        # Administrative leave extends a holiday for workers; a Saturday or
        # Sunday entry would mean the date was misread.
        for entry in ADMINISTRATIVE_LEAVE:
            assert entry.date.weekday() < 5, entry


class TestBuildCalendar:
    def test_unsourced_entry_is_refused(self) -> None:
        bogus = Holiday(date(2020, 7, 1), "uydurma", TYPE_ADMIN_LEAVE, False, "")
        with pytest.raises(ValueError, match="source_url"):
            build_calendar([2020], extra=[bogus])

    def test_extra_overrides_library_for_same_day(self) -> None:
        override = Holiday(
            date(2024, 4, 9), "tam gun oldu", TYPE_ADMIN_LEAVE, False, "https://example.test/x"
        )
        frame = build_calendar([2024], extra=[override])
        row = frame[frame["date"] == "2024-04-09"].iloc[0]
        assert row["type"] == TYPE_ADMIN_LEAVE
        assert not row["is_half_day"]


class TestReferenceCsv:
    def test_loads_with_expected_columns(self) -> None:
        frame = load_calendar()
        assert list(frame.columns) == ["date", "name", "type", "is_half_day", "source_url"]
        assert not frame.empty

    def test_covers_the_project_window(self) -> None:
        frame = load_calendar()
        years = {day.year for day in frame["date"]}
        assert {2016, 2026}.issubset(years)

    def test_every_row_has_a_source(self) -> None:
        frame = load_calendar()
        assert frame["source_url"].str.len().gt(0).all()

    def test_dates_are_unique(self) -> None:
        frame = load_calendar()
        assert not frame["date"].duplicated().any()

    def test_verified_leave_days_survived_into_the_csv(self) -> None:
        frame = load_calendar()
        stored = set(frame.loc[frame["type"] == TYPE_ADMIN_LEAVE, "date"])
        for entry in ADMINISTRATIVE_LEAVE:
            assert entry.date in stored, entry


class TestHolidayBlocks:
    def test_consecutive_days_form_one_block(self) -> None:
        blocks = holiday_blocks(load_calendar()).set_index("date")
        # 9-15 July 2022: bayram, two leave days, then 15 July.
        assert blocks.loc[date(2022, 7, 9), "block_length"] == 7
        assert blocks.loc[date(2022, 7, 9), "position_in_block"] == 1
        assert blocks.loc[date(2022, 7, 15), "position_in_block"] == 7

    def test_half_days_are_not_in_blocks(self) -> None:
        blocks = set(holiday_blocks(load_calendar())["date"])
        assert date(2024, 4, 9) not in blocks  # bayram eve, a working morning
        assert date(2024, 4, 10) in blocks

    def test_empty_frame_keeps_its_columns(self) -> None:
        frame = load_calendar().iloc[0:0]
        blocks = holiday_blocks(frame)
        assert list(blocks.columns) == [
            "date",
            "block_id",
            "position_in_block",
            "block_length",
        ]


class TestDailyFeatures:
    def test_bayram_block_is_described(self) -> None:
        feats = daily_calendar_features(date(2024, 6, 14), date(2024, 6, 22)).set_index("date")
        assert feats.loc[date(2024, 6, 15), "is_half_day"]
        assert not feats.loc[date(2024, 6, 15), "is_holiday"]
        assert feats.loc[date(2024, 6, 16), "block_length"] == 6
        assert feats.loc[date(2024, 6, 21), "position_in_block"] == 6
        assert feats.loc[date(2024, 6, 21), "holiday_type"] == TYPE_ADMIN_LEAVE

    def test_distance_to_holiday_is_zero_on_a_holiday(self) -> None:
        feats = daily_calendar_features(date(2024, 6, 14), date(2024, 6, 22)).set_index("date")
        assert feats.loc[date(2024, 6, 17), "days_to_holiday"] == 0
        assert feats.loc[date(2024, 6, 14), "days_to_holiday"] == 2

    def test_one_row_per_day(self) -> None:
        feats = daily_calendar_features(date(2023, 1, 1), date(2023, 12, 31))
        assert len(feats) == 365

    def test_dst_spring_day_still_yields_one_row(self) -> None:
        # 27 March 2016 is 23 hours long locally; a day feature is still one row.
        feats = daily_calendar_features(date(2016, 3, 26), date(2016, 3, 28))
        assert len(feats) == 3


class TestRamadan:
    def test_window_precedes_the_bayram(self) -> None:
        ((lo, hi),) = ramadan_windows([2024])
        assert hi == date(2024, 4, 9)  # day before Ramazan Bayrami
        assert lo == date(2024, 3, 11)

    def test_flag_is_true_inside_and_false_outside(self) -> None:
        feats = daily_calendar_features(date(2025, 2, 25), date(2025, 4, 3)).set_index("date")
        assert feats.loc[date(2025, 3, 10), "is_ramadan"]
        assert not feats.loc[date(2025, 2, 25), "is_ramadan"]
        assert not feats.loc[date(2025, 4, 3), "is_ramadan"]

    def test_every_year_in_window_has_one(self) -> None:
        assert len(ramadan_windows(range(2016, 2028))) == 12


class TestBreaks:
    def test_evidence_is_labelled_for_every_boundary(self) -> None:
        for item in BREAKS:
            assert item.start_evidence in (SOURCED, MODELLING_CHOICE)
            assert item.end_evidence in (SOURCED, MODELLING_CHOICE)
            assert item.source_url.startswith("https://")

    def test_open_ended_break_covers_the_present(self) -> None:
        quake = next(item for item in BREAKS if item.name == "earthquake_2023")
        assert quake.end is None
        assert quake.covers(date(2026, 1, 1))
        assert not quake.covers(date(2023, 2, 5))

    def test_full_lockdown_sits_inside_the_regime(self) -> None:
        during = breaks_for(date(2021, 5, 1))
        assert {item.name for item in during} == {"covid_regime", "covid_full_lockdown"}

    def test_acute_earthquake_window_is_bounded(self) -> None:
        assert break_flags(date(2023, 2, 6))["earthquake_acute"]
        last = date(2023, 2, 6 + EARTHQUAKE_ACUTE_DAYS - 1)
        assert break_flags(last)["earthquake_acute"]
        assert not break_flags(date(2023, 2, 6 + EARTHQUAKE_ACUTE_DAYS))["earthquake_acute"]

    def test_quiet_day_has_no_flags(self) -> None:
        assert not any(break_flags(date(2019, 6, 1)).values())
