"""Run the walk-forward backtest end to end and store what it produced.

Before this module the repository could *score* a stored prediction frame but
not *produce* one: the parquet under ``data/processed`` and the summary under
``reports`` both came from scripts that were never committed. A reader could
therefore audit the numbers only by trusting them. Everything the README
quotes now has a command behind it.

The model registry here is deliberately explicit rather than a plugin scan.
Which models enter a published comparison is an editorial decision, and the
N-HiTS entry in particular is excluded from the daily run on purpose (see
``docs/adr/0005-nhits-yalniz-karsilastirmada.md``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from loadforecast.config import PATHS, Settings, get_settings
from loadforecast.features import store
from loadforecast.ingest.storage import read_series
from loadforecast.models.base import Forecaster
from loadforecast.models.benchmarks import SeasonalNaive
from loadforecast.models.lgbm import LightGBMQuantile
from loadforecast.reporting import backtest as reporting

logger = logging.getLogger(__name__)

#: Where a run's predictions are kept. Not committed: it is derived data, and
#: the report built from it is the publishable artefact.
PREDICTIONS_FILENAME = "backtest_predictions.parquet"
COMPARISON_FILENAME = "headtohead_predictions.parquet"

#: The daily comparison. Seasonal naive is kept alongside the real model
#: because a skill figure without its baseline is unreadable.
DEFAULT_MODELS = ("lightgbm_quantile", "seasonal_naive")

#: The deep-learning comparison, run on demand. Excluded from the default set
#: so neither CI nor the daily workflow has to install torch.
COMPARISON_MODELS = ("lightgbm_quantile", "nhits_quantile")


def _nhits_builder(settings: Settings, matrix: pd.DataFrame) -> Callable[[], Forecaster]:
    """Build an N-HiTS factory, importing neuralforecast only when asked.

    The import lives here so that ``loadforecast backtest`` works in an
    environment without the ``dl`` extra, which is how CI runs.
    """
    from loadforecast.models.nhits import NHiTSQuantile, series_from_matrix

    series = series_from_matrix(matrix)
    return lambda: NHiTSQuantile(settings=settings, series=series)


def model_builders(
    names: Sequence[str], settings: Settings, matrix: pd.DataFrame
) -> dict[str, Callable[[], Forecaster]]:
    """Resolve model names to factories, failing loudly on an unknown name."""
    known: dict[str, Callable[[], Callable[[], Forecaster]]] = {
        "lightgbm_quantile": lambda: lambda: LightGBMQuantile(settings=settings),
        "seasonal_naive": lambda: lambda: SeasonalNaive(),
        "nhits_quantile": lambda: _nhits_builder(settings, matrix),
    }
    unknown = [name for name in names if name not in known]
    if unknown:
        raise KeyError(f"unknown model(s) {unknown}; known: {sorted(known)}")
    return {name: known[name]() for name in names}


def _price_series(raw_root: Path | None = None) -> tuple[pd.Series | None, pd.Series | None]:
    """The two settlement prices, or nothing if they have not been ingested.

    Returned as a pair of Nones rather than raising: the backtest's own scores
    do not depend on prices, and only the business metric is lost. Losing it
    silently would be worse, so the caller logs.
    """
    root = (raw_root or PATHS.raw) / "epias"
    mcp = read_series(root, "mcp")
    smp = read_series(root, "smp")
    if mcp.empty or smp.empty:
        return None, None
    return (
        mcp.set_index(pd.DatetimeIndex(mcp["ts_utc"]))["mcp_try"],
        smp.set_index(pd.DatetimeIndex(smp["ts_utc"]))["smp_try"],
    )


def run_models(
    names: Sequence[str] = DEFAULT_MODELS,
    start: date | None = None,
    end: date | None = None,
    settings: Settings | None = None,
    root: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Walk every named model over the window and return one stacked frame."""
    from loadforecast.backtest.walkforward import walk_forward

    settings = settings or get_settings()
    matrix = store.load(root=root)
    issue_dates = sorted(matrix["issue_date"].unique())
    start = start or settings.backtest_start_date
    end = end or issue_dates[-1]

    builders = model_builders(names, settings, matrix)
    frames: list[pd.DataFrame] = []
    folds: dict[str, int] = {}
    for name, build in builders.items():
        result = walk_forward(
            matrix,
            build,
            settings.quantiles,
            start=start,
            end=end,
            retrain_every_days=settings.lgbm_retrain_every_days,
            settings=settings,
        )
        predictions = result.predictions.copy()
        predictions["model"] = name
        frames.append(predictions)
        folds[name] = len(result.folds)
        logger.info(
            "%s: %d folds, %d rows, %d days skipped",
            name,
            len(result.folds),
            len(predictions),
            len(result.skipped),
        )
    return pd.concat(frames, ignore_index=True), folds


def shared_hours(frame: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Keep only the hours every named model actually served.

    A deep model that declines an issuance for want of history would otherwise
    be scored on an easier subset than its rival, and the comparison would
    read as a win it did not earn.
    """
    from loadforecast.models.evaluate import quantile_column

    settings = get_settings()
    columns = [quantile_column(quantile) for quantile in settings.quantiles]
    served = frame.dropna(subset=columns)
    counts = served.groupby(["ts_utc", "issue_date"], sort=False)["model"].nunique()
    keep = counts[counts == len(models)].index
    indexed = served.set_index(["ts_utc", "issue_date"])
    return indexed.loc[indexed.index.isin(keep)].reset_index()


def run(
    names: Sequence[str] = DEFAULT_MODELS,
    start: date | None = None,
    end: date | None = None,
    filename: str = PREDICTIONS_FILENAME,
    report_filename: str = reporting.REPORT_FILENAME,
    shared_only: bool = False,
    settings: Settings | None = None,
    root: Path | None = None,
) -> tuple[Path, Path]:
    """Backtest, store the predictions, and write the report built from them.

    ``shared_only`` scores the report on the hours every model served. It is
    off for the daily set, where the naive baseline serves everything, and on
    for the deep comparison, where N-HiTS declines issuances it has too little
    contiguous history for. The stored parquet always keeps every row: the
    restriction belongs to the comparison, not to the record of what ran.
    """
    settings = settings or get_settings()
    predictions, folds = run_models(names, start, end, settings, root)

    target = (root or PATHS.processed) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(target, index=False)
    logger.info("wrote %s (%d rows)", target, len(predictions))

    mcp, smp = _price_series()
    if mcp is None:
        logger.warning("no price series stored; the report will carry no cost section")
    scored = shared_hours(predictions, names) if shared_only else predictions
    if shared_only:
        logger.info("scoring %d of %d rows, served by every model", len(scored), len(predictions))
    report = reporting.measure(scored, mcp, smp, settings=settings, folds=folds)
    written = reporting.write_report(report, filename=report_filename)
    return target, written
