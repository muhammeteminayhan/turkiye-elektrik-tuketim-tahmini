"""Measure the feature matrix and write the report the README quotes.

No figure about this pipeline is typed by hand anywhere in the repository.
Everything the documentation claims about coverage, skipped days or
zero-variance columns is read back out of the JSON this module writes, so a
claim that stops being true stops appearing.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from loadforecast.config import ISTANBUL, PATHS, Settings, get_settings
from loadforecast.features.build import (
    TARGET_COLUMN,
    FeatureInputs,
    attach_target,
    build_matrix,
    feature_columns,
    issuance_dates,
)

REPORT_FILENAME = "feature_matrix.json"

#: A column whose standard deviation falls below this is reported as carrying
#: no information. Measured and named rather than dropped silently: ADR 0001
#: makes the same argument about a constant earthquake flag, and the decision
#: belongs in the open.
VARIANCE_FLOOR = 1e-12


def _zero_variance(matrix: pd.DataFrame, columns: list[str]) -> list[str]:
    numeric = matrix[columns].select_dtypes("number")
    spread = numeric.std(ddof=0)
    return sorted(spread.loc[spread.fillna(0.0) <= VARIANCE_FLOOR].index)


def _skip_summary(skipped: dict[date, str]) -> dict[str, object]:
    if not skipped:
        return {"count": 0, "dates": [], "first": None, "last": None}
    days = sorted(skipped)
    reasons = Counter(
        "missing leakage-free temperature" if "temperature" in text else "before model start"
        for text in skipped.values()
    )
    return {
        "count": len(days),
        "first": days[0].isoformat(),
        "last": days[-1].isoformat(),
        "contiguous": (days[-1] - days[0]).days + 1 == len(days),
        "dates": [day.isoformat() for day in days],
        "reasons": dict(reasons),
    }


def _window_section(served: list[date], settings: Settings) -> dict[str, object]:
    return {
        "model_start_date": settings.model_start_date.isoformat(),
        "backtest_start_date": settings.backtest_start_date.isoformat(),
        "first_issue_date": served[0].isoformat() if served else None,
        "last_issue_date": served[-1].isoformat() if served else None,
        "weather_lead_days": settings.weather_lead_days,
        "issuance_time_local": settings.issuance_time_local.isoformat(),
    }


def _features_section(matrix: pd.DataFrame, columns: list[str]) -> dict[str, object]:
    return {
        "count": len(columns),
        "names": columns,
        "null_counts": {
            name: int(matrix[name].isna().sum()) for name in columns if matrix[name].isna().any()
        },
        "zero_variance": _zero_variance(matrix, columns),
    }


def _target_section(matrix: pd.DataFrame) -> dict[str, object]:
    target = matrix[TARGET_COLUMN]
    return {
        "column": TARGET_COLUMN,
        "nulls": int(target.isna().sum()),
        "null_note": ("unrealised hours of the day in flight at ingest time, not a data defect"),
        "min_mwh": round(float(target.min()), 2),
        "max_mwh": round(float(target.max()), 2),
        "mean_mwh": round(float(target.mean()), 2),
    }


def _regime_section(matrix: pd.DataFrame) -> dict[str, int]:
    """How many target days each regime flag actually covers.

    Reported because ADR 0001 reasons about these counts; a flag that turns
    out to cover no days is a flag that cannot be doing what the ADR claims.
    """
    names = (
        "is_holiday",
        "is_half_day",
        "is_ramadan",
        "is_pandemic",
        "is_full_lockdown",
        "earthquake_acute",
    )
    return {
        name: int(matrix.loc[matrix[name].astype(bool), "target_date"].nunique())
        for name in names
        if name in matrix.columns
    }


def measure(
    inputs: FeatureInputs,
    start: date | None = None,
    end: date | None = None,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Build the matrix over a window and describe what came out."""
    settings = settings or get_settings()
    # The newest issuance that can be served is the day before the last
    # target day the forecast product covers.
    last_hour = inputs.forecast_temperature.dropna().index.max()
    final_issue = end or last_hour.tz_convert(ISTANBUL).date() - timedelta(days=1)
    dates = issuance_dates(start or settings.model_start_date, final_issue, settings)
    matrix, skipped = build_matrix(dates, inputs, settings)
    matrix = attach_target(matrix, inputs.consumption)
    columns = feature_columns(matrix)
    served = sorted(matrix["issue_date"].unique()) if not matrix.empty else []

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "window": _window_section(served, settings),
        "issuances": {
            "requested": len(dates),
            "served": len(served),
            "skipped": len(skipped),
            "served_pct": round(100.0 * len(served) / len(dates), 2) if dates else None,
        },
        "skipped": _skip_summary(skipped),
        "rows": {
            "total": len(matrix),
            "hours_per_day": sorted(
                int(value) for value in matrix.groupby("issue_date").size().unique()
            ),
        },
        "features": _features_section(matrix, columns),
        "target": _target_section(matrix),
        "regime_days": _regime_section(matrix),
    }


def write_report(report: dict[str, object], root: Path | None = None) -> Path:
    target = (root or PATHS.reports) / REPORT_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return target


def run(
    root: Path | None = None,
    data_root: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Load the stored data, measure the matrix, write the report.

    ``data_root`` is separate from ``root`` so that the report destination and
    the data source can be pointed somewhere else independently, which is what
    the CLI and the tests both need.
    """
    settings = settings or get_settings()
    inputs = FeatureInputs.load(root=data_root)
    return write_report(measure(inputs, settings=settings), root)
