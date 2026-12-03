"""Data-quality measurement for every ingested series.

Where :mod:`loadforecast.ingest.schemas` draws a hard line that stops the
pipeline, this module measures the things that are simply true about this data
and must be known rather than prevented: publication lag, gaps, implausible
values, and how each series behaves on the 23-hour daylight-saving day.

Completeness is measured against a *canonical* index built from Turkish local
days, so a 23-hour day is expected to have 23 hours and is not reported as an
hour missing. That is the whole reason this is not a one-line resample.

The result is written to ``reports/data_quality.json``, which is the only
place the README is allowed to read these numbers from.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from loadforecast.config import ISTANBUL, PATHS, WEATHER_HOURLY_VARIABLES, Settings, get_settings
from loadforecast.ingest.epias import SERIES as EPIAS_SERIES
from loadforecast.ingest.schemas import schema_for, validate
from loadforecast.ingest.storage import TS_COLUMN, read_series
from loadforecast.ingest.weather import PROVINCE_COLUMN
from loadforecast.ingest.weather import SOURCES as WEATHER_SOURCES
from loadforecast.timeutils import expected_hourly_index, irregular_days, local_day_hour_count

logger = logging.getLogger(__name__)

REPORT_FILENAME = "data_quality.json"

#: Bands a value is *normally* in. Unlike the schema bounds these are not
#: errors; a count outside them is a signal worth a human glance.
TYPICAL_BANDS: dict[str, tuple[float, float]] = {
    "consumption_mwh": (15_000.0, 65_000.0),
    "load_plan_mwh": (15_000.0, 65_000.0),
    "temperature_2m": (-25.0, 48.0),
    "relative_humidity_2m": (0.0, 100.0),
    "cloud_cover": (0.0, 100.0),
    "shortwave_radiation": (0.0, 1_200.0),
}


def git_commit() -> str | None:
    """Short commit hash, so every reported number is traceable to code."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=PATHS.root,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _gap_runs(missing: pd.DatetimeIndex) -> list[dict[str, object]]:
    """Consecutive missing hours collapsed into runs, longest first."""
    if len(missing) == 0:
        return []
    ordered = missing.sort_values()
    breaks = (ordered.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
    runs = []
    for _, group in ordered.to_series().groupby(breaks):
        runs.append(
            {
                "start_utc": group.min().isoformat(),
                "end_utc": group.max().isoformat(),
                "hours": len(group),
            }
        )
    runs.sort(key=lambda run: run["hours"], reverse=True)
    return runs


def completeness(
    instants: pd.Series,
    start: date,
    end: date,
    *,
    max_gaps_listed: int = 10,
) -> dict[str, object]:
    """Compare the instants present against the canonical local-day index."""
    expected = expected_hourly_index(start, end)
    present = pd.DatetimeIndex(pd.Series(instants).drop_duplicates().sort_values())
    missing = expected.difference(present)
    unexpected = present.difference(expected)
    runs = _gap_runs(missing)
    return {
        "expected_hours": len(expected),
        "present_hours": len(present),
        "missing_hours": len(missing),
        "missing_pct": round(len(missing) / len(expected) * 100.0, 4) if len(expected) else 0.0,
        "unexpected_hours": len(unexpected),
        "gap_count": len(runs),
        "longest_gap_hours": runs[0]["hours"] if runs else 0,
        "gaps": runs[:max_gaps_listed],
    }


def column_stats(values: pd.Series, name: str) -> dict[str, object]:
    """Null, zero, range and out-of-band counts for one value column."""
    numeric = pd.to_numeric(values, errors="coerce")
    non_null = numeric.dropna()
    stats: dict[str, object] = {
        "nulls": int(numeric.isna().sum()),
        "null_pct": round(float(numeric.isna().mean()) * 100.0, 4) if len(numeric) else 0.0,
        "zeros": int((non_null == 0).sum()),
    }
    if non_null.empty:
        stats |= {"min": None, "max": None, "mean": None, "outside_typical_band": None}
        return stats
    low, high = TYPICAL_BANDS.get(name, (float("-inf"), float("inf")))
    stats |= {
        "min": round(float(non_null.min()), 3),
        "max": round(float(non_null.max()), 3),
        "mean": round(float(non_null.mean()), 3),
        "outside_typical_band": int(((non_null < low) | (non_null > high)).sum()),
        "typical_band": None if low == float("-inf") else [low, high],
    }
    return stats


def coverage_dates(frame: pd.DataFrame, column: str) -> dict[str, str | None]:
    """First and last local date on which a column actually has a value.

    This is what makes the weather asymmetry visible: the forecast product
    carries temperature years before it carries humidity.
    """
    valid = frame.loc[frame[column].notna(), TS_COLUMN]
    if valid.empty:
        return {"first": None, "last": None}
    local = valid.dt.tz_convert(ISTANBUL)
    return {"first": str(local.min().date()), "last": str(local.max().date())}


def dst_day_check(frame: pd.DataFrame, start: date, end: date) -> list[dict[str, object]]:
    """Row counts on every irregular local day in the window.

    A 23-hour day holding 23 rows is the pass condition. EPIAS returns 24 raw
    rows for 2016-03-27, so this is the check that proves normalisation worked
    rather than assuming it.
    """
    irregular = irregular_days(start, end)
    if irregular.empty or frame.empty:
        return []
    local_dates = frame[TS_COLUMN].dt.tz_convert(ISTANBUL).dt.date
    counts = local_dates.value_counts()
    rows = []
    for record in irregular.itertuples():
        actual = int(counts.get(record.date, 0))
        rows.append(
            {
                "date": record.date.isoformat(),
                "kind": record.kind,
                "expected_hours": int(record.hours),
                "actual_rows": actual,
                "ok": actual == int(record.hours),
            }
        )
    return rows


def series_report(
    frame: pd.DataFrame,
    *,
    name: str,
    value_columns: Sequence[str],
    start: date,
    end: date,
    description: str = "",
) -> dict[str, object]:
    """Quality block for one single-keyed series."""
    report: dict[str, object] = {
        "series": name,
        "description": description,
        "rows": len(frame),
        "duplicate_instants": int(frame[TS_COLUMN].duplicated().sum()) if not frame.empty else 0,
    }
    if frame.empty:
        report |= {"status": "empty"}
        return report

    local = frame[TS_COLUMN].dt.tz_convert(ISTANBUL)
    report |= {
        "first_local_date": str(local.min().date()),
        "last_local_date": str(local.max().date()),
        "completeness": completeness(frame[TS_COLUMN], start, end),
        "columns": {column: column_stats(frame[column], column) for column in value_columns},
        "coverage": {column: coverage_dates(frame, column) for column in value_columns},
        "dst_days": dst_day_check(frame, start, end),
    }

    try:
        validate(frame, schema_for(name))
        report["schema"] = {"valid": True}
    except Exception as exc:
        report["schema"] = {"valid": False, "error": str(exc)[:2000]}
    return report


def weather_report(
    frame: pd.DataFrame,
    *,
    name: str,
    start: date,
    end: date,
    description: str = "",
    leakage_free: bool = False,
) -> dict[str, object]:
    """Quality block for one long-format weather product."""
    report: dict[str, object] = {
        "series": name,
        "description": description,
        "leakage_free": leakage_free,
        "rows": len(frame),
    }
    if frame.empty:
        report |= {"status": "empty"}
        return report

    local = frame[TS_COLUMN].dt.tz_convert(ISTANBUL)
    report |= {
        "provinces": int(frame[PROVINCE_COLUMN].nunique()),
        "first_local_date": str(local.min().date()),
        "last_local_date": str(local.max().date()),
        "duplicate_keys": int(frame.duplicated(subset=[TS_COLUMN, PROVINCE_COLUMN]).sum()),
        "columns": {
            column: column_stats(frame[column], column) for column in WEATHER_HOURLY_VARIABLES
        },
        "coverage": {column: coverage_dates(frame, column) for column in WEATHER_HOURLY_VARIABLES},
        "per_province_rows": {
            str(province): int(count)
            for province, count in frame[PROVINCE_COLUMN].value_counts().sort_index().items()
        },
    }

    # Completeness is measured on one province: every province shares the same
    # instant grid, so eleven copies of the same answer would only add noise.
    reference = frame[PROVINCE_COLUMN].iloc[0]
    one = frame.loc[frame[PROVINCE_COLUMN] == reference]
    report["completeness_reference_province"] = str(reference)
    report["completeness"] = completeness(one[TS_COLUMN], start, end)
    report["dst_days"] = dst_day_check(one, start, end)

    try:
        validate(frame, schema_for(name))
        report["schema"] = {"valid": True}
    except Exception as exc:
        report["schema"] = {"valid": False, "error": str(exc)[:2000]}
    return report


def build_report(
    *,
    settings: Settings | None = None,
    epias_root: Path | None = None,
    weather_root: Path | None = None,
    end: date | None = None,
    weather_starts: Mapping[str, date] | None = None,
) -> dict[str, object]:
    """Measure every stored series and return one report structure."""
    settings = settings or get_settings()
    epias_root = epias_root or (PATHS.raw / "epias")
    weather_root = weather_root or (PATHS.raw / "weather")
    end = end or datetime.now(ISTANBUL).date()
    start = settings.data_start_date

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "irregular_local_days": [
            {"date": r.date.isoformat(), "hours": int(r.hours), "kind": r.kind}
            for r in irregular_days(start, end).itertuples()
        ],
        "epias": {},
        "weather": {},
    }

    for name, series in EPIAS_SERIES.items():
        frame = read_series(epias_root, name)
        report["epias"][name] = series_report(
            frame,
            name=name,
            value_columns=series.value_columns,
            start=start,
            end=end,
            description=series.description,
        )

    for name, source in WEATHER_SOURCES.items():
        frame = read_series(weather_root, name)
        source_start = (weather_starts or {}).get(name, start)
        report["weather"][name] = weather_report(
            frame,
            name=name,
            start=source_start,
            end=end,
            description=source.description,
            leakage_free=source.leakage_free,
        )

    return report


def write_report(report: Mapping[str, object], path: Path | None = None) -> Path:
    """Write the report as formatted JSON under ``reports/``."""
    target = path or (PATHS.reports / REPORT_FILENAME)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def local_day_hours(day: date) -> int:
    """Re-exported for convenience in notebooks and tests."""
    return local_day_hour_count(day)
