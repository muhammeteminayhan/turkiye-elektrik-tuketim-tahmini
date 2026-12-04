"""Build the feature matrix and keep it on disk.

The matrix is derived data: every row can be rebuilt from the raw store, so
it is not committed. It is kept as a file anyway because building it takes
minutes and both the backtest and the daily forecast need the same rows -
rebuilding it twice would be slow and, worse, would let the two drift.

This module exists because the matrix used to be produced by a script that
lived outside the package. Two modules read the file and nothing shipped
could write it, which is the kind of gap that only shows up on a machine
that is not the one it was developed on.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from loadforecast.config import PATHS, Settings, get_settings
from loadforecast.features.build import (
    FeatureInputs,
    attach_target,
    build_matrix,
    issuance_dates,
)
from loadforecast.ingest.storage import read_series
from loadforecast.models.benchmarks import OFFICIAL_COLUMN, official_reference

logger = logging.getLogger(__name__)

FILENAME = "features.parquet"
SKIPPED_FILENAME = "features_skipped.json"


def matrix_path(root: Path | None = None) -> Path:
    return (root or PATHS.processed) / FILENAME


def load(root: Path | None = None) -> pd.DataFrame:
    """Read the stored matrix, with a message that says how to make one."""
    path = matrix_path(root)
    if not path.exists():
        raise FileNotFoundError(
            f"no feature matrix at {path}; run `loadforecast build-features` first"
        )
    return pd.read_parquet(path)


def _attach_official(matrix: pd.DataFrame, raw_root: Path | None) -> pd.DataFrame:
    """Add the EPIAS load plan as a reference column, when it is stored.

    Not a feature: the plan for the target day is published after this
    project's issuance, so it is a benchmark to be scored against and
    nothing else. It belongs in the matrix because the backtest and the
    report both compare against it, and a matrix built without it silently
    loses that comparison - which is exactly what happened the first time
    this module was written.
    """
    plan = read_series((raw_root or PATHS.raw) / "epias", "load_plan")
    if plan.empty:
        logger.warning("no stored load plan; the matrix carries no official benchmark")
        return matrix
    series = plan.set_index("ts_utc")["load_plan_mwh"].sort_index()
    attached = official_reference(matrix, series)
    missing = int(attached[OFFICIAL_COLUMN].isna().sum())
    if missing:
        logger.info("%d target hours have no stored official plan", missing)
    return attached


def rebuild(
    end: date | None = None,
    settings: Settings | None = None,
    inputs: FeatureInputs | None = None,
    root: Path | None = None,
    raw_root: Path | None = None,
) -> dict[str, object]:
    """Build every issuance from the stored inputs and write the matrix.

    The days that could not be served are written beside it rather than
    logged and forgotten: a run that silently served fewer issuances than
    the last one is exactly what a stored count makes visible.
    """
    settings = settings or get_settings()
    inputs = inputs or FeatureInputs.load()
    last = end or inputs.consumption.index.max().date()

    requested = issuance_dates(settings.model_start_date, last, settings)
    matrix, skipped = build_matrix(requested, inputs, settings)
    matrix = attach_target(matrix, inputs.consumption)
    matrix = _attach_official(matrix, raw_root)

    path = matrix_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(path, index=False)

    summary = {
        "rows": len(matrix),
        "issuances_requested": len(requested),
        "issuances_served": int(matrix["issue_date"].nunique()),
        "issuances_skipped": len(skipped),
        "first_issue_date": str(matrix["issue_date"].min()),
        "last_issue_date": str(matrix["issue_date"].max()),
        "official_hours": int(matrix[OFFICIAL_COLUMN].notna().sum())
        if OFFICIAL_COLUMN in matrix.columns
        else 0,
        "skipped": {str(day): reason for day, reason in sorted(skipped.items())},
    }
    path.with_name(SKIPPED_FILENAME).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(
        "wrote %s: %d rows, %d of %d issuances served",
        path,
        len(matrix),
        summary["issuances_served"],
        len(requested),
    )
    return {"path": path, **summary}


__all__ = ["FILENAME", "SKIPPED_FILENAME", "load", "matrix_path", "rebuild"]
