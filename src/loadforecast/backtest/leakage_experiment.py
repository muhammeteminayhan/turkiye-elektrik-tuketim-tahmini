"""What leaky weather is worth, measured instead of asserted.

Everything else in this project argues that the target day's weather must come
from a forecast produced in advance. This module puts a number on that
argument by running the identical pipeline three times, changing one thing:

``archive``
    ERA5 reanalysis actuals. What the weather turned out to be. Unknowable on
    the issuance morning, and the upper bound a perfect weather forecast
    would reach.
``analysis``
    Open-Meteo's historical-forecast product, stitched from the first hours of
    each model run. Near-actual, and widely mistaken for a forecast because it
    comes from a forecast API.
``forecast``
    ``previous-runs`` at lead 2. The only one of the three with a fixed,
    auditable lead time, and the only one this project's models use.

**The gate cannot catch this substitution, and that is the point worth
recording.** :mod:`loadforecast.features.cutoff` enforces *when* a value was
publishable, not *what* produced it; handing archive values to the slot
reserved for the forecast product passes every check. The real defence is
that ``FeatureInputs.load`` reads each series from its own store, and this
module is the single place that deliberately crosses the wires, labelled as
such. A leak of this kind is invisible to a test and obvious in a report,
which is why the report exists.

All three variants are scored on exactly the hours the honest variant can
serve. The forecast product has a 22-day outage, and letting the leaky
variants keep those days would hand them 22 extra days of winter -- a
comparison decided by sample rather than by information.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from loadforecast.backtest.walkforward import walk_forward
from loadforecast.config import PATHS, Settings, get_settings
from loadforecast.features.build import (
    FeatureInputs,
    attach_target,
    build_matrix,
    issuance_dates,
    national_series,
)
from loadforecast.ingest.storage import read_series
from loadforecast.models.evaluate import evaluate
from loadforecast.models.lgbm import LightGBMQuantile

logger = logging.getLogger(__name__)

#: Variant name to the stored weather series its target-day temperature comes
#: from, with whether using it would be a leak.
VARIANTS: dict[str, tuple[str, bool]] = {
    "archive": ("archive", True),
    "analysis": ("analysis", True),
    "forecast": ("forecast", False),
}

HONEST_VARIANT = "forecast"


@dataclass(frozen=True, slots=True)
class VariantResult:
    name: str
    source: str
    leaky: bool
    scores: dict[str, object]


def variant_inputs(
    name: str,
    base: FeatureInputs,
    weights: pd.Series | None = None,
    data_root: Path | None = None,
) -> FeatureInputs:
    """``base`` with the target-day temperature taken from ``name``'s series.

    The lagged weather features keep coming from the archive in every variant.
    They are observed by issuance in all three cases, so changing them too
    would confound the experiment with a second difference.
    """
    if name not in VARIANTS:
        raise KeyError(f"unknown variant {name!r}; known: {sorted(VARIANTS)}")
    source, _ = VARIANTS[name]
    if name == HONEST_VARIANT:
        return base
    frame = read_series((data_root or PATHS.raw) / "weather", source)
    if frame.empty:
        raise ValueError(f"no stored weather for the {source!r} product")
    return FeatureInputs(
        consumption=base.consumption,
        forecast_temperature=national_series(frame, weights=weights),
        archive_temperature=base.archive_temperature,
        calendar=base.calendar,
    )


def common_issue_dates(matrices: dict[str, pd.DataFrame]) -> list[date]:
    """Issuance days every variant managed to build."""
    served = [set(frame["issue_date"].unique()) for frame in matrices.values()]
    return sorted(set.intersection(*served)) if served else []


def run_experiment(
    quantiles: Sequence[float] | None = None,
    settings: Settings | None = None,
    end: date | None = None,
    inputs: FeatureInputs | None = None,
    hold_calibration_constant: bool = True,
) -> dict[str, object]:
    """Score every variant on identical hours and report the gap.

    ``hold_calibration_constant`` turns off cross-fitted calibration for all
    three variants. The experiment asks what the *weather source* is worth, so
    the calibration treatment is held fixed rather than varied alongside it;
    identical treatment on identical hours is what makes the difference
    attributable. It also keeps the run to one fit per fold instead of four,
    which is the difference between half an hour and half a morning.
    """
    settings = settings or get_settings()
    if hold_calibration_constant:
        settings = settings.model_copy(update={"lgbm_calibration_folds": 0})
    quantiles = tuple(quantiles or settings.quantiles)
    base = inputs or FeatureInputs.load()
    last = end or (base.consumption.index.max().date())

    matrices: dict[str, pd.DataFrame] = {}
    skips: dict[str, int] = {}
    for name in VARIANTS:
        prepared = variant_inputs(name, base)
        matrix, skipped = build_matrix(
            issuance_dates(settings.model_start_date, last, settings), prepared, settings
        )
        matrices[name] = attach_target(matrix, base.consumption)
        skips[name] = len(skipped)
        logger.info("variant %s built %d rows, skipped %d days", name, len(matrix), len(skipped))

    shared = common_issue_dates(matrices)
    if not shared:
        raise ValueError("the variants share no issuance day; nothing to compare")

    results: list[VariantResult] = []
    for name, (source, leaky) in VARIANTS.items():
        matrix = matrices[name]
        aligned = matrix.loc[matrix["issue_date"].isin(shared)]
        outcome = walk_forward(
            aligned,
            lambda: LightGBMQuantile(settings),
            quantiles,
            settings.backtest_start_date,
            last,
            settings.lgbm_retrain_every_days,
            settings,
        )
        scores = evaluate(outcome.predictions, quantiles)
        scores.pop("pinball_mwh", None)
        results.append(VariantResult(name, source, leaky, scores))

    return _summarise(results, shared, skips, quantiles, settings)


def _summarise(
    results: Sequence[VariantResult],
    shared: Sequence[date],
    skips: dict[str, int],
    quantiles: Sequence[float],
    settings: Settings,
) -> dict[str, object]:
    honest = next(item for item in results if item.name == HONEST_VARIANT)
    honest_mape = float(honest.scores["mape_pct"])
    table = []
    for item in results:
        mape = float(item.scores["mape_pct"])
        table.append(
            {
                "variant": item.name,
                "weather_source": item.source,
                "leaky": item.leaky,
                **item.scores,
                # How much apparent accuracy the leak buys. Positive means the
                # leaky variant looks better than the honest one.
                "mape_advantage_pp": honest_mape - mape,
                "mape_advantage_pct_of_honest": (
                    (honest_mape - mape) / honest_mape * 100.0 if honest_mape else None
                ),
            }
        )
    return {
        "note": (
            "Identical pipeline, identical scored hours, identical calibration "
            "treatment; only the target-day temperature source differs. The "
            "cutoff gate enforces when a value was publishable, not what "
            "produced it, so these substitutions pass every check - which is "
            "why the comparison is reported rather than left to a test."
        ),
        "calibration_folds": settings.lgbm_calibration_folds,
        "window": {
            "issuance_days_shared": len(shared),
            "first_issue_date": shared[0].isoformat(),
            "last_issue_date": shared[-1].isoformat(),
            "backtest_start_date": settings.backtest_start_date.isoformat(),
            "quantiles": list(quantiles),
            "retrain_every_days": settings.lgbm_retrain_every_days,
        },
        "build_skips_by_variant": skips,
        "variants": table,
    }
