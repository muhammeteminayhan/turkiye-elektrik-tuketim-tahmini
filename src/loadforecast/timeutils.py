"""Timezone-safe helpers shared by ingestion, features and backtesting.

Turkey ran daylight saving time until September 2016 and has been on a fixed
UTC+03:00 offset since. That means the data set opened by this project starts
inside the DST era: some local days have 23 hours and some have 25. Every
conversion here goes through the IANA database via :mod:`zoneinfo` instead of
arithmetic on a hard-coded offset, so the transitions are derived rather than
listed by hand.

The canonical internal representation is a UTC instant. Local wall-clock time
is derived from it for display, calendar features and daily grouping -- never
the other way round.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime, timedelta

import pandas as pd

from loadforecast.config import ISTANBUL, UTC

HOURS_IN_REGULAR_DAY = 24


def local_midnight(day: date) -> datetime:
    """Midnight at the start of ``day`` in Turkish local time.

    Turkey's DST transitions always happened at 01:00, 03:00 or 04:00 local
    time, never at midnight, so the start of a local day is never ambiguous
    or non-existent and needs no fold handling.
    """
    return datetime(day.year, day.month, day.day, tzinfo=ISTANBUL)


def local_day_bounds_utc(day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Half-open UTC bounds ``[start, end)`` of one Turkish local day."""
    start = pd.Timestamp(local_midnight(day)).tz_convert(UTC)
    end = pd.Timestamp(local_midnight(day + timedelta(days=1))).tz_convert(UTC)
    return start, end


def local_day_hour_count(day: date) -> int:
    """How many hours ``day`` actually has in Turkish local time.

    Returns 23 on a spring-forward day, 25 on an autumn fall-back day and 24
    otherwise. Derived from the elapsed absolute time between two local
    midnights, so it stays correct for any tz database update.
    """
    start, end = local_day_bounds_utc(day)
    return round((end - start).total_seconds() / 3600)


def local_day_hour_index(day: date) -> pd.DatetimeIndex:
    """UTC instants of every hour belonging to one Turkish local day.

    The length equals :func:`local_day_hour_count`, so a 25-hour day yields
    25 instants, two of which share the same local wall-clock hour.
    """
    start, end = local_day_bounds_utc(day)
    return pd.date_range(start=start, end=end, freq="h", inclusive="left", tz=UTC)


def iter_dates(start: date, end: date) -> Iterator[date]:
    """Every date from ``start`` to ``end`` inclusive."""
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def irregular_days(start: date, end: date) -> pd.DataFrame:
    """Every local day in the range that does not have 24 hours.

    Columns: ``date``, ``hours``, ``kind`` (``"short"`` for 23-hour
    spring-forward days, ``"long"`` for 25-hour fall-back days).
    """
    rows = [
        {
            "date": day,
            "hours": hours,
            "kind": "short" if hours < HOURS_IN_REGULAR_DAY else "long",
        }
        for day in iter_dates(start, end)
        if (hours := local_day_hour_count(day)) != HOURS_IN_REGULAR_DAY
    ]
    return pd.DataFrame(rows, columns=["date", "hours", "kind"])


def expected_hourly_index(start: date, end: date) -> pd.DatetimeIndex:
    """Complete hourly UTC index covering the local days ``start``..``end``.

    Built from local day boundaries, so DST days contribute 23 or 25 hours
    and the index length is the true number of hours in the period.
    """
    first, _ = local_day_bounds_utc(start)
    _, last = local_day_bounds_utc(end)
    return pd.date_range(start=first, end=last, freq="h", inclusive="left", tz=UTC)


def parse_epias_timestamps(values: pd.Series) -> pd.Series:
    """Parse EPIAS ISO-8601 timestamps into UTC instants.

    EPIAS serialises ``yyyy-MM-dd'T'HH:mm:ssXXX`` and carries the offset that
    applied at the time, so pre-2016 rows arrive as ``+02:00`` or ``+03:00``.
    Parsing with the offset -- rather than stripping it and assuming +03:00 --
    is what makes DST days unambiguous.
    """
    return pd.to_datetime(values, format="ISO8601", utc=True)


def add_local_columns(frame: pd.DataFrame, utc_column: str = "ts_utc") -> pd.DataFrame:
    """Return a copy with Turkish local time derived from a UTC column.

    Adds ``ts_local`` (tz-aware Europe/Istanbul) and ``date_local`` (the local
    calendar day, which is what "day-ahead" means for this market).
    """
    local = frame[utc_column].dt.tz_convert(ISTANBUL)
    return frame.assign(ts_local=local, date_local=local.dt.date)
