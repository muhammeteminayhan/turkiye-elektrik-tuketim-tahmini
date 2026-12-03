"""Parquet storage for raw series, partitioned by local year.

Idempotency contract: ingesting the same period twice leaves byte-identical
partitions. Rows are keyed by their UTC instant, so a re-fetch replaces a day
instead of appending a second copy of it. That is what lets the daily workflow
re-request a short revision window on every run without the file growing.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from loadforecast.config import ISTANBUL
from loadforecast.timeutils import iter_dates

TS_COLUMN = "ts_utc"


def series_dir(root: Path, series: str) -> Path:
    """Directory holding every partition of one series."""
    return root / series


def partition_file(root: Path, series: str, year: int) -> Path:
    """Parquet file for one local year of one series."""
    return series_dir(root, series) / f"year={year}" / "part.parquet"


def _resolve_keys(frame: pd.DataFrame, key_columns: Sequence[str] | None) -> list[str]:
    """Dedupe key for a series, defaulting to the instant alone."""
    keys = list(key_columns) if key_columns else [TS_COLUMN]
    missing = [column for column in keys if column not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing key columns: {missing}")
    return keys


def read_series(root: Path, series: str) -> pd.DataFrame:
    """Every stored row for a series, sorted by instant; empty if none."""
    files = sorted(series_dir(root, series).glob("year=*/part.parquet"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return frame.sort_values(TS_COLUMN, ignore_index=True)


def stored_local_dates(root: Path, series: str) -> set[date]:
    """Local calendar days for which at least one row is stored."""
    frame = read_series(root, series)
    if frame.empty:
        return set()
    local = frame[TS_COLUMN].dt.tz_convert(ISTANBUL)
    return set(local.dt.date)


def write_series(
    frame: pd.DataFrame,
    root: Path,
    series: str,
    *,
    key_columns: Sequence[str] | None = None,
) -> list[Path]:
    """Merge ``frame`` into stored data and rewrite the affected partitions.

    New rows win over stored rows with the same key, because EPIAS revises
    recent values. Partitioning is by *local* year: a Turkish calendar year is
    what every downstream grouping uses. ``key_columns`` defaults to the
    instant alone; long-format series such as per-province weather pass
    ``("ts_utc", "province")`` so that provinces are not collapsed.
    """
    if frame.empty:
        return []
    if TS_COLUMN not in frame.columns:
        raise ValueError(f"frame is missing the {TS_COLUMN!r} column")

    incoming = frame.copy()
    keys = _resolve_keys(incoming, key_columns)
    local_year = incoming[TS_COLUMN].dt.tz_convert(ISTANBUL).dt.year
    written: list[Path] = []

    for year in sorted(local_year.unique()):
        target = partition_file(root, series, int(year))
        part = incoming.loc[local_year == year]
        if target.exists():
            part = pd.concat([pd.read_parquet(target), part], ignore_index=True)
        part = (
            part.drop_duplicates(subset=keys, keep="last")
            .sort_values(TS_COLUMN, ignore_index=True)
            .reset_index(drop=True)
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".parquet.tmp")
        part.to_parquet(tmp, index=False)
        tmp.replace(target)
        written.append(target)

    return written


def _group_consecutive(days: list[date]) -> list[tuple[date, date]]:
    """Collapse a sorted list of days into inclusive consecutive ranges."""
    if not days:
        return []
    ranges: list[tuple[date, date]] = []
    start = previous = days[0]
    for day in days[1:]:
        if day == previous + timedelta(days=1):
            previous = day
            continue
        ranges.append((start, previous))
        start = previous = day
    ranges.append((start, previous))
    return ranges


def missing_ranges(
    stored: set[date],
    start: date,
    end: date,
    *,
    chunk_days: int,
    revision_days: int = 0,
) -> list[tuple[date, date]]:
    """Date ranges that still have to be fetched, split into request chunks.

    Any day not already stored is included. The most recent ``revision_days``
    days of the window are always included even when stored, because EPIAS
    revises recent values after first publication.
    """
    if start > end:
        return []
    if chunk_days < 1:
        raise ValueError("chunk_days must be at least 1")

    revision_cutoff = end - timedelta(days=max(revision_days - 1, 0))
    wanted = [
        day
        for day in iter_dates(start, end)
        if day not in stored or (revision_days > 0 and day >= revision_cutoff)
    ]

    chunks: list[tuple[date, date]] = []
    for range_start, range_end in _group_consecutive(wanted):
        cursor = range_start
        while cursor <= range_end:
            chunk_end = min(cursor + timedelta(days=chunk_days - 1), range_end)
            chunks.append((cursor, chunk_end))
            cursor = chunk_end + timedelta(days=1)
    return chunks
