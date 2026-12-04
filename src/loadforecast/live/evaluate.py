"""Score the forecasts this project actually published.

The backtest is a claim about what would have happened. This is the claim
that can be checked by anyone who clones the repository: each file under
``forecasts/`` is dated before the day it predicts, and the outcome arrives
afterwards. A backtest can be quietly re-run until it flatters; a published
forecast cannot be, which is why the live score is reported separately
rather than folded into the backtest numbers.

Only hours whose outcome has arrived are scored, and the count of hours still
waiting is reported alongside -- a live score that silently dropped the
unresolved hours would improve every time the pipeline failed to publish.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from loadforecast.config import PATHS, Settings, get_settings
from loadforecast.ingest.storage import read_series
from loadforecast.live.forecast import load_all
from loadforecast.models.benchmarks import OFFICIAL_COLUMN
from loadforecast.models.evaluate import evaluate, skill_against
from loadforecast.models.metrics import mape

logger = logging.getLogger(__name__)

TS = "ts_utc"
TARGET_COLUMN = "target_mwh"
REPORT_FILENAME = "live_metrics.json"


def attach_outcomes(
    forecasts: pd.DataFrame,
    consumption: pd.Series,
    official: pd.Series | None = None,
) -> pd.DataFrame:
    """Join realised load, and the official plan where it is stored."""
    frame = forecasts.copy()
    frame[TARGET_COLUMN] = frame[TS].map(consumption)
    if official is not None:
        frame[OFFICIAL_COLUMN] = frame[TS].map(official)
    return frame


def _load_series(root: Path | None = None) -> tuple[pd.Series, pd.Series | None]:
    raw = root or PATHS.raw
    consumption = read_series(raw / "epias", "consumption")
    if consumption.empty:
        raise ValueError("no stored consumption; the live score needs outcomes")
    plan = read_series(raw / "epias", "load_plan")
    official = plan.set_index(TS)["load_plan_mwh"].sort_index() if not plan.empty else None
    return consumption.set_index(TS)["consumption_mwh"].sort_index(), official


def _daily_table(scored: pd.DataFrame) -> list[dict[str, object]]:
    """Per-issuance MAPE, so a bad day is visible rather than averaged off."""
    rows = []
    for issue_date, group in scored.groupby("issue_date"):
        row: dict[str, object] = {
            "issue_date": str(issue_date),
            "hours": len(group),
            "mape_pct": mape(group[TARGET_COLUMN], group["p50"]),
        }
        if OFFICIAL_COLUMN in group.columns and group[OFFICIAL_COLUMN].notna().any():
            row["official_mape_pct"] = mape(group[TARGET_COLUMN], group[OFFICIAL_COLUMN])
        rows.append(row)
    return rows


def measure(
    quantiles: Sequence[float] | None = None,
    settings: Settings | None = None,
    forecasts: pd.DataFrame | None = None,
    root: Path | None = None,
) -> dict[str, object]:
    """Score every published forecast whose outcome has arrived."""
    settings = settings or get_settings()
    quantiles = tuple(quantiles or settings.quantiles)
    published = load_all() if forecasts is None else forecasts

    report: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "quantiles": list(quantiles),
        "published_hours": len(published),
    }
    if published.empty:
        report["status"] = "no forecasts published yet"
        report["scored_hours"] = 0
        return report

    consumption, official = _load_series(root)
    joined = attach_outcomes(published, consumption, official)
    scored = joined.dropna(subset=[TARGET_COLUMN])

    report["awaiting_outcome_hours"] = int(len(joined) - len(scored))
    report["scored_hours"] = len(scored)
    report["issuance_days_published"] = int(published["issue_date"].nunique())
    if scored.empty:
        report["status"] = "published, but no outcome has arrived yet"
        return report

    report["status"] = "scored"
    report["window"] = {
        "first_issue_date": str(scored["issue_date"].min()),
        "last_issue_date": str(scored["issue_date"].max()),
        "issuance_days_scored": int(scored["issue_date"].nunique()),
    }
    report["scores"] = evaluate(scored, quantiles)
    if OFFICIAL_COLUMN in scored.columns and scored[OFFICIAL_COLUMN].notna().any():
        report["vs_official"] = skill_against(scored, OFFICIAL_COLUMN, quantiles)
    report["by_day"] = _daily_table(scored)
    return report


def write_report(report: dict[str, object], root: Path | None = None) -> Path:
    target = (root or PATHS.reports) / REPORT_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def run(root: Path | None = None, settings: Settings | None = None) -> Path:
    """Measure and write; the entry point the daily workflow calls."""
    return write_report(measure(settings=settings), root=root)


__all__ = ["REPORT_FILENAME", "attach_outcomes", "measure", "run", "write_report"]
