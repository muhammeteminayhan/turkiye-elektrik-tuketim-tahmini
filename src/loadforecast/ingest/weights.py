"""Province consumption weights for the national weather aggregate.

Weighting temperature by *consumption* rather than by population is what makes
an industrial province such as Kocaeli count for what it actually draws from
the grid. The shares come from the EPIAS ``percentage-consumption-info``
service, so no weight here is copied from an external table.

That service cannot be used as-is, and the validation below is the reason this
module exists rather than being three lines inside ``weather.py``. Measuring
every monthly period from 2016-01 to 2026-10 showed four distinct regimes:

===========================  ================================================
2016-01 .. 2018-09           empty; the service returns no rows
2018-10 .. 2018-12           10-11 provinces only, one of them at ~50%
2019                         34-51 provinces, Istanbul-Europe at 29-40%
2020-03 .. 2021-02           corrupted: six south-eastern provinces report
                             totals about a hundred times too large, with
                             Sanliurfa alone shown as 32-50% of the country
2021-03 onwards              stable: ~80 provinces, Istanbul-Europe 12-18%,
                             national totals of 12-21 TWh per month
===========================  ================================================

The ``consumptionRatioBasedOnProvince`` column is no refuge: it always sums to
100% because it normalises whatever ``generalTotal`` says, so during the
corrupted months it faithfully reports Sanliurfa as half the country. Taking
either column on trust would have produced a national temperature series
dominated by one south-eastern province, silently poisoning every weather
feature downstream. Periods are therefore gated on three plausibility rules
and rejected periods are reported, never quietly averaged in.

The measurement window also ends before the backtest window begins: weights
are a fitted quantity, so deriving them from test-period consumption would
leak the evaluation period into a training feature.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from loadforecast.config import PATHS, PROVINCES, Province, Settings, get_settings
from loadforecast.ingest.epias import EpiasClient

logger = logging.getLogger(__name__)

WEIGHTS_FILENAME = "province_weights.csv"
SOURCE_URL = (
    "https://seffaflik.epias.com.tr/electricity-service/v1/consumption/"
    "data/percentage-consumption-info"
)

#: Turkish letters folded to ASCII so a name from the API and an alias in the
#: configuration compare equal regardless of case or diacritics.
_FOLD = str.maketrans(
    {
        "İ": "I",
        "ı": "i",
        "Ş": "S",
        "ş": "s",
        "Ğ": "G",
        "ğ": "g",
        "Ü": "U",
        "ü": "u",
        "Ö": "O",
        "ö": "o",
        "Ç": "C",
        "ç": "c",
        "Â": "A",
        "â": "a",
        "Î": "I",
        "î": "i",
        "Û": "U",
        "û": "u",
    }
)


def fold_province_name(name: str) -> str:
    """Comparison key for a Turkish province name."""
    folded = str(name).translate(_FOLD).upper().replace("-", " ")
    return " ".join(folded.split())


def monthly_periods(start: date, end: date) -> Iterator[date]:
    """First day of each month from ``start`` to ``end`` inclusive."""
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield date(year, month, 1)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


@dataclass
class WeightsResult:
    """Weights, plus everything needed to judge whether to trust them."""

    table: pd.DataFrame
    national_coverage_pct: float
    accepted_periods: list[date] = field(default_factory=list)
    rejected_periods: dict[str, str] = field(default_factory=dict)

    @property
    def start(self) -> date:
        return min(self.accepted_periods)

    @property
    def end(self) -> date:
        return max(self.accepted_periods)

    def as_series(self) -> pd.Series:
        return self.table.set_index("province")["weight"]

    def as_dict(self) -> dict[str, object]:
        return {
            "accepted_periods": len(self.accepted_periods),
            "rejected_periods": len(self.rejected_periods),
            "rejections": {str(k): v for k, v in sorted(self.rejected_periods.items())},
            "window": [self.start.isoformat(), self.end.isoformat()],
            "national_coverage_pct": round(self.national_coverage_pct, 2),
            "weights": {
                row.province: round(float(row.weight), 6) for row in self.table.itertuples()
            },
        }


def fetch_shares(client: EpiasClient, start: date, end: date) -> pd.DataFrame:
    """Monthly per-province consumption, long format.

    Columns: ``period``, ``epias_province``, ``consumption_mwh``.
    """
    frames: list[pd.DataFrame] = []
    for period in monthly_periods(start, end):
        raw = client.call("percentage-consumption-info", period=period.isoformat())
        if raw.empty or "province" not in raw.columns:
            logger.warning("province shares: no rows for %s", period)
            continue
        frames.append(
            pd.DataFrame(
                {
                    "period": period,
                    "epias_province": raw["province"].astype(str),
                    "consumption_mwh": pd.to_numeric(raw["generalTotal"], errors="coerce"),
                }
            )
        )
        logger.info("province shares %s: %d provinces", period, len(raw))
    if not frames:
        return pd.DataFrame(columns=["period", "epias_province", "consumption_mwh"])
    return pd.concat(frames, ignore_index=True)


def rejection_reason(period_rows: pd.DataFrame, settings: Settings) -> str | None:
    """Why one monthly period is implausible, or ``None`` if it is usable."""
    values = period_rows["consumption_mwh"].dropna()
    if len(values) < settings.weights_min_provinces:
        return f"only {len(values)} provinces (<{settings.weights_min_provinces})"
    total = float(values.sum())
    if not settings.weights_min_total_mwh <= total <= settings.weights_max_total_mwh:
        return f"national total {total:,.0f} MWh outside the plausible band"
    top_share = float(values.max()) / total * 100.0
    if top_share > settings.weights_max_province_share_pct:
        return (
            f"largest province is {top_share:.1f}% of the national total "
            f"(>{settings.weights_max_province_share_pct:.0f}%)"
        )
    return None


def build_weights(
    shares: pd.DataFrame,
    provinces: Sequence[Province] = PROVINCES,
    settings: Settings | None = None,
) -> WeightsResult:
    """Aggregate monthly shares into one weight per weather point.

    Each accepted period is normalised to shares *within that period* before
    averaging, so a month with an inflated national total cannot dominate.
    Weights sum to one across the sampled provinces;
    ``national_coverage_pct`` separately records how much of the country they
    represent, which is the figure a reader should judge the sampling by.
    """
    settings = settings or get_settings()
    if shares.empty:
        raise ValueError("no province shares were fetched")

    accepted: list[date] = []
    rejected: dict[str, str] = {}
    per_period: list[pd.Series] = []

    for period, rows in shares.groupby("period", sort=True):
        reason = rejection_reason(rows, settings)
        if reason is not None:
            rejected[str(period)] = reason
            logger.warning("province shares %s rejected: %s", period, reason)
            continue
        valid = rows.dropna(subset=["consumption_mwh"])
        share = valid.set_index(valid["epias_province"].map(fold_province_name))["consumption_mwh"]
        per_period.append(share.groupby(level=0).sum() / share.sum())
        accepted.append(period)

    if not per_period:
        raise ValueError(f"every period failed the plausibility gates; rejections: {rejected}")

    mean_share = pd.concat(per_period, axis=1).mean(axis=1, skipna=True)

    rows_out = []
    for province in provinces:
        keys = {fold_province_name(alias) for alias in province.epias_aliases}
        matched = mean_share[mean_share.index.isin(keys)]
        if matched.empty:
            raise ValueError(
                f"no EPIAS province matched {province.name!r}; aliases={province.epias_aliases}"
            )
        rows_out.append(
            {
                "province": province.name,
                "epias_names": "|".join(sorted(matched.index)),
                "national_share_pct": float(matched.sum()) * 100.0,
            }
        )

    table = pd.DataFrame(rows_out)
    coverage = float(table["national_share_pct"].sum())
    table["weight"] = table["national_share_pct"] / coverage
    table = table.sort_values("weight", ascending=False, ignore_index=True)

    return WeightsResult(
        table=table[["province", "epias_names", "weight", "national_share_pct"]],
        national_coverage_pct=coverage,
        accepted_periods=accepted,
        rejected_periods=rejected,
    )


def weights_path(root: Path | None = None) -> Path:
    return (root or PATHS.reference) / WEIGHTS_FILENAME


def write_weights(result: WeightsResult, root: Path | None = None) -> Path:
    """Persist weights as a small, reviewable CSV that is committed."""
    target = weights_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    result.table.assign(
        period_start=result.start.isoformat(),
        period_end=result.end.isoformat(),
        accepted_periods=len(result.accepted_periods),
        rejected_periods=len(result.rejected_periods),
        national_coverage_pct=round(result.national_coverage_pct, 4),
        source_url=SOURCE_URL,
    ).to_csv(target, index=False, float_format="%.6f")
    return target


def load_weights(root: Path | None = None) -> pd.Series:
    """Weights indexed by province name, as written by :func:`write_weights`."""
    target = weights_path(root)
    if not target.exists():
        raise FileNotFoundError(
            f"{target} is missing; run `loadforecast ingest` to build province weights"
        )
    return pd.read_csv(target).set_index("province")["weight"]


def ingest_weights(
    *,
    client: EpiasClient | None = None,
    settings: Settings | None = None,
    provinces: Sequence[Province] = PROVINCES,
    root: Path | None = None,
) -> WeightsResult:
    """Measure province weights and write them to the reference directory."""
    settings = settings or get_settings()
    client = client or EpiasClient(settings)
    shares = fetch_shares(client, settings.weights_start_period, settings.weights_end_period)
    result = build_weights(shares, provinces, settings)
    write_weights(result, root)
    return result
