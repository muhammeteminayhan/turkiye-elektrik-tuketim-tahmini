"""Turn a walk-forward run into the report every quoted figure comes from.

No number about model performance is typed by hand anywhere in this
repository. The README reads this file, so a claim that stops being true
stops appearing.

The breakdowns are included because the pooled metric hides the interesting
part. This model's error on ordinary working days is less than half its error
on public holidays, and a single national MAPE says nothing about that.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from loadforecast.config import PATHS, Settings, get_settings
from loadforecast.models.benchmarks import OFFICIAL_COLUMN
from loadforecast.models.evaluate import (
    breakdown,
    evaluate,
    quantile_column,
    skill_against,
    with_breakdown_keys,
)
from loadforecast.models.imbalance import (
    SPREAD_COLUMN,
    attach_prices,
    compare_costs,
)

REPORT_FILENAME = "backtest_summary.json"
MODEL_COLUMN = "model"

#: Staleness buckets, in days since the fitting model was trained. Reported
#: because the measured residual spread grows with staleness, so a score
#: quoted without its retraining cadence is not reproducible.
STALENESS_EDGES: tuple[int, ...] = (-1, 6, 13, 20, 29)
STALENESS_LABELS: tuple[str, ...] = ("0-6", "7-13", "14-20", "21-29")

BREAKDOWN_KEYS: tuple[str, ...] = (
    "hour_local",
    "day_kind",
    "season",
    "staleness_bucket",
    "issue_year",
)


def _jsonable(value: object) -> object:
    """Make numpy and pandas scalars survive json.dumps."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(float(value)) else float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _clean(scores: dict[str, object]) -> dict[str, object]:
    return {key: _jsonable(value) for key, value in scores.items()}


def prepare(
    predictions: pd.DataFrame,
    mcp: pd.Series | None = None,
    smp: pd.Series | None = None,
) -> pd.DataFrame:
    """Add the grouping keys and, when prices are given, the spread."""
    frame = with_breakdown_keys(predictions)
    # The calibration correction is measured on one window and applied to
    # others, so how well it travels across years is a property the report
    # has to expose rather than average away.
    if "issue_date" in frame.columns:
        frame["issue_year"] = pd.to_datetime(frame["issue_date"]).dt.year
    if "staleness_days" in frame.columns:
        frame["staleness_bucket"] = pd.cut(
            frame["staleness_days"],
            list(STALENESS_EDGES),
            labels=list(STALENESS_LABELS),
        ).astype("object")
    if mcp is not None and smp is not None:
        frame = attach_prices(frame, mcp, smp)
    return frame


def _breakdowns(
    frame: pd.DataFrame, quantiles: Sequence[float]
) -> dict[str, list[dict[str, object]]]:
    tables: dict[str, list[dict[str, object]]] = {}
    for key in BREAKDOWN_KEYS:
        if key not in frame.columns:
            continue
        table = breakdown(frame.dropna(subset=[key]), key, quantiles)
        tables[key] = [_clean(row) for row in table.to_dict(orient="records")]
    return tables


def _model_section(frame: pd.DataFrame, quantiles: Sequence[float]) -> dict[str, object]:
    scores = evaluate(frame, quantiles)
    section: dict[str, object] = {"scores": _clean(scores)}
    if OFFICIAL_COLUMN in frame.columns:
        section["vs_official"] = _clean(skill_against(frame, OFFICIAL_COLUMN, quantiles))
    section["breakdowns"] = _breakdowns(frame, quantiles)
    return section


def _cost_section(
    frame: pd.DataFrame, quantiles: Sequence[float]
) -> list[dict[str, object]] | None:
    """Imbalance cost for each model's median against the official plan."""
    if SPREAD_COLUMN not in frame.columns:
        return None
    median = quantile_column(min(quantiles, key=lambda value: abs(value - 0.5)))
    wide = frame.pivot_table(index="ts_utc", columns=MODEL_COLUMN, values=median, aggfunc="first")
    reference = frame.drop_duplicates("ts_utc").set_index("ts_utc")
    joined = wide.join(
        reference[[OFFICIAL_COLUMN, SPREAD_COLUMN, "target_mwh"]], how="inner"
    ).reset_index()
    columns = [*wide.columns, OFFICIAL_COLUMN]
    table = compare_costs(joined, columns)
    return [_clean(row) for row in table.to_dict(orient="records")]


def measure(
    predictions: pd.DataFrame,
    mcp: pd.Series | None = None,
    smp: pd.Series | None = None,
    settings: Settings | None = None,
    folds: dict[str, int] | None = None,
) -> dict[str, object]:
    """Every figure the report quotes, from one walk-forward output."""
    settings = settings or get_settings()
    quantiles = tuple(settings.quantiles)
    frame = prepare(predictions, mcp, smp)
    issue_dates = sorted(frame["issue_date"].unique())

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "window": {
            "first_issue_date": issue_dates[0].isoformat(),
            "last_issue_date": issue_dates[-1].isoformat(),
            "issuance_days": len(issue_dates),
            "backtest_start_date": settings.backtest_start_date.isoformat(),
            "model_start_date": settings.model_start_date.isoformat(),
            "quantiles": list(quantiles),
            "retrain_every_days": settings.lgbm_retrain_every_days,
            "issuance_time_local": settings.issuance_time_local.isoformat(),
            "weather_lead_days": settings.weather_lead_days,
        },
        "folds_by_model": folds or {},
        "official_benchmark": {
            "column": OFFICIAL_COLUMN,
            "note": (
                "EPIAS load plan. Not a feature: the gate places its target-day "
                "publication at 14:00 local on day D, after the 10:00 issuance, "
                "so this project forecasts four hours earlier than the benchmark "
                "it is compared against. That publication time is a sourced "
                "assumption from the day-ahead market timeline, not yet measured."
            ),
        },
        "models": {
            str(name): _model_section(group, quantiles)
            for name, group in frame.groupby(MODEL_COLUMN)
        },
        "imbalance_cost": _cost_section(frame, quantiles),
    }


def write_report(
    report: dict[str, object],
    root: Path | None = None,
    filename: str = REPORT_FILENAME,
) -> Path:
    """Store one measured report. The filename is a parameter because the
    N-HiTS comparison is the same measurement over a different model set, and
    writing it over the published summary would replace a four-year window
    with a two-year one."""
    target = (root or PATHS.reports) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return target
