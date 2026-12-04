"""Compare the live score with the backtest, and say when it has slipped.

A backtest says what the model would have done. The live score says what it
did. The gap between them is the thing worth watching: it widens when the
data changes, when a source starts publishing later, or when the model has
aged past the regime it was fitted on.

Deliberately dull arithmetic. The point is not a clever test but a number
that is computed the same way every day and cannot be argued with after the
fact, plus an explicit refusal to judge before there are enough days to
judge on.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from loadforecast.config import PATHS, Settings, get_settings

logger = logging.getLogger(__name__)

REPORT_FILENAME = "drift.json"
BACKTEST_FILENAME = "backtest_summary.json"
LIVE_FILENAME = "live_metrics.json"
PRIMARY_MODEL = "lightgbm_quantile"

STATUS_OK = "ok"
STATUS_DEGRADED = "degraded"
STATUS_INSUFFICIENT = "insufficient_live_days"
STATUS_MISSING = "missing_input"


def _read(path: Path) -> dict[str, object] | None:
    if not path.exists():
        logger.warning("no %s; cannot compare", path.name)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compare(
    live: dict[str, object] | None,
    backtest: dict[str, object] | None,
    settings: Settings | None = None,
) -> dict[str, object]:
    """The verdict, with every number it rests on."""
    settings = settings or get_settings()
    if live is None or backtest is None:
        return {"status": STATUS_MISSING, "detail": "live or backtest report absent"}

    models = backtest.get("models", {})
    reference = models.get(PRIMARY_MODEL, {}).get("scores", {}) if isinstance(models, dict) else {}
    backtest_mape = reference.get("mape_pct")
    live_scores = live.get("scores") or {}
    live_mape = live_scores.get("mape_pct")
    window = live.get("window") or {}
    scored_days = int(window.get("issuance_days_scored", 0) or 0)

    verdict: dict[str, object] = {
        "backtest_mape_pct": backtest_mape,
        "live_mape_pct": live_mape,
        "live_days_scored": scored_days,
        "minimum_days": settings.drift_min_scored_days,
        "tolerance_pct": settings.drift_mape_tolerance_pct,
    }
    # Order matters. A live report that exists but has scored nothing yet is
    # the normal state on day one, not a broken input: reporting it as
    # missing would send a reader looking for a corrupt file. Only a report
    # that has enough days *and* still carries no MAPE is an anomaly.
    if scored_days < settings.drift_min_scored_days:
        verdict["status"] = STATUS_INSUFFICIENT
        verdict["detail"] = (
            f"{scored_days} scored day(s); {settings.drift_min_scored_days} needed before judging"
        )
        return verdict
    if backtest_mape is None or live_mape is None:
        verdict["status"] = STATUS_MISSING
        verdict["detail"] = "one of the reports carries no MAPE"
        return verdict

    excess = (live_mape - backtest_mape) / backtest_mape * 100.0
    verdict["excess_pct"] = excess
    verdict["status"] = STATUS_DEGRADED if excess > settings.drift_mape_tolerance_pct else STATUS_OK
    verdict["detail"] = (
        f"live MAPE {live_mape:.3f}% against backtest {backtest_mape:.3f}%, "
        f"{excess:+.1f}% of the backtest figure"
    )
    return verdict


def measure(root: Path | None = None, settings: Settings | None = None) -> dict[str, object]:
    folder = root or PATHS.reports
    return compare(
        _read(folder / LIVE_FILENAME), _read(folder / BACKTEST_FILENAME), settings=settings
    )


def write_report(report: dict[str, object], root: Path | None = None) -> Path:
    target = (root or PATHS.reports) / REPORT_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def run(root: Path | None = None, settings: Settings | None = None) -> dict[str, object]:
    report = measure(root=root, settings=settings)
    write_report(report, root=root)
    return report


__all__ = [
    "REPORT_FILENAME",
    "STATUS_DEGRADED",
    "STATUS_INSUFFICIENT",
    "STATUS_MISSING",
    "STATUS_OK",
    "compare",
    "measure",
    "run",
    "write_report",
]
