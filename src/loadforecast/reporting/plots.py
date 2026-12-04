"""Figures for the README, drawn from the backtest output.

Each figure answers a question the pooled metrics cannot. The reliability
curve is the important one: it is the only figure that shows whether the
interval means what it claims, and it is drawn whether or not the answer
flatters the model.

Labels are Turkish because the README is; identifiers stay English.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from loadforecast.config import PATHS
from loadforecast.models import metrics
from loadforecast.models.benchmarks import OFFICIAL_COLUMN
from loadforecast.models.evaluate import quantile_column, with_breakdown_keys

logger = logging.getLogger(__name__)

MODEL_COLUMN = "model"
TARGET = "target_mwh"
PRIMARY_MODEL = "lightgbm_quantile"

#: Colours chosen to stay legible in greyscale, since a README figure gets
#: screenshotted and pasted more often than it gets opened.
MODEL_COLOUR = "#1f4e79"
BAND_COLOUR = "#9dc3e6"
ACTUAL_COLOUR = "#111111"
OFFICIAL_COLOUR = "#c55a11"
FIGSIZE = (10.0, 4.5)
#: Scored hours a month needs before it is drawn beside full months. The
#: window ends mid-month, and two partial days plotted next to thirty full
#: ones read as a model falling apart rather than as a short month.
MONTH_MIN_HOURS = 336
DPI = 140


def _finish(fig: plt.Figure, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    logger.info("wrote %s", target)
    return target


def _primary(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.loc[predictions[MODEL_COLUMN] == PRIMARY_MODEL]


def sample_week(
    predictions: pd.DataFrame,
    start: pd.Timestamp | None = None,
    root: Path | None = None,
) -> Path:
    """One week of forecast, interval and outcome.

    A figure anyone can read without knowing what a pinball loss is, and the
    only one that shows the shape of the error rather than its size.

    The week is the midpoint of the scored period unless the caller names one.
    A sample week is the easiest figure in a report to cherry-pick, so the
    rule is mechanical and stated: whatever lands in the middle is what gets
    drawn, flattering or not.
    """
    frame = _primary(predictions).sort_values("ts_utc")
    begin = start or frame["ts_utc"].iloc[len(frame) // 2]
    window = frame.loc[
        (frame["ts_utc"] >= begin) & (frame["ts_utc"] < begin + pd.Timedelta(days=7))
    ]
    local = window["ts_utc"].dt.tz_convert("Europe/Istanbul")

    fig, axis = plt.subplots(figsize=FIGSIZE)
    axis.fill_between(
        local,
        window[quantile_column(0.1)],
        window[quantile_column(0.9)],
        color=BAND_COLOUR,
        alpha=0.55,
        label="P10-P90 araligi",
    )
    axis.plot(local, window[quantile_column(0.5)], color=MODEL_COLOUR, lw=1.6, label="P50 tahmin")
    axis.plot(local, window[TARGET], color=ACTUAL_COLOUR, lw=1.2, label="Gerceklesen")
    if OFFICIAL_COLUMN in window.columns:
        axis.plot(
            local,
            window[OFFICIAL_COLUMN],
            color=OFFICIAL_COLOUR,
            lw=1.0,
            ls="--",
            label="Resmi EPIAS plani",
        )
    axis.set_ylabel("MWh")
    axis.set_title(
        f"Gun oncesi tahmin, ornek hafta ({local.iloc[0]:%d.%m.%Y} - {local.iloc[-1]:%d.%m.%Y})"
    )
    axis.legend(loc="upper left", fontsize=8, ncols=2)
    axis.grid(alpha=0.25)
    return _finish(fig, (root or PATHS.images) / "ornek_hafta.png")


def reliability(
    predictions: pd.DataFrame,
    quantiles: Sequence[float],
    root: Path | None = None,
) -> Path:
    """Observed against nominal coverage, per quantile.

    The figure that can embarrass the model, which is why it is in the README
    rather than only in the JSON. A point below the diagonal is a quantile
    that is exceeded more often than it claims.
    """
    frame = _primary(predictions)
    actual = frame[TARGET].to_numpy(dtype="float64")
    observed = []
    for quantile in sorted(quantiles):
        predicted = frame[quantile_column(quantile)].to_numpy(dtype="float64")
        (left, right), _ = metrics.finite_rows(actual, predicted)
        observed.append(float((left <= right).mean() * 100.0))

    nominal = [quantile * 100.0 for quantile in sorted(quantiles)]
    fig, axis = plt.subplots(figsize=(5.2, 5.0))
    axis.plot([0, 100], [0, 100], color="#888888", ls=":", lw=1, label="Ideal")
    axis.plot(nominal, observed, "o-", color=MODEL_COLOUR, lw=1.8, label="Olculen")
    for x, y in zip(nominal, observed, strict=True):
        axis.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(8, -4), fontsize=8)
    axis.set_xlabel("Nominal kantil (%)")
    axis.set_ylabel("Gozlenen asilmama orani (%)")
    axis.set_title("Kalibrasyon: iddia edilen ve olculen")
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    return _finish(fig, (root or PATHS.images) / "kalibrasyon.png")


def error_by_hour(
    predictions: pd.DataFrame,
    root: Path | None = None,
) -> Path:
    """MAPE per local hour, model against the official plan."""
    frame = _primary(predictions)
    rows = []
    for hour, group in frame.groupby("hour_local"):
        row = {"hour": int(hour), "model": metrics.mape(group[TARGET], group[quantile_column(0.5)])}
        if OFFICIAL_COLUMN in group.columns:
            row["official"] = metrics.mape(group[TARGET], group[OFFICIAL_COLUMN])
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("hour")

    fig, axis = plt.subplots(figsize=FIGSIZE)
    axis.plot(table["hour"], table["model"], "o-", color=MODEL_COLOUR, label="Bu model (P50)")
    if "official" in table.columns:
        axis.plot(
            table["hour"],
            table["official"],
            "s--",
            color=OFFICIAL_COLOUR,
            label="Resmi EPIAS plani",
        )
    axis.set_xlabel("Yerel saat")
    axis.set_ylabel("MAPE (%)")
    # Named from the table rather than asserted. The first draft of this
    # title claimed the morning ramp was hardest; the figure it sat above
    # peaked in the early afternoon. A caption that argues with its own data
    # is worse than no caption.
    worst = int(table.loc[table["model"].idxmax(), "hour"])
    axis.set_title(f"Saate gore hata: en zor saat {worst:02d}:00")
    axis.set_xticks(range(0, 24, 2))
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    return _finish(fig, (root or PATHS.images) / "saate_gore_hata.png")


def error_by_day_kind(
    predictions: pd.DataFrame,
    root: Path | None = None,
) -> Path:
    """MAPE by kind of day, which is where this model is weakest."""
    frame = with_breakdown_keys(_primary(predictions))
    rows = []
    for kind, group in frame.groupby("day_kind"):
        row = {
            "kind": str(kind),
            "days": int(group["target_date"].nunique()),
            "model": metrics.mape(group[TARGET], group[quantile_column(0.5)]),
        }
        if OFFICIAL_COLUMN in group.columns:
            row["official"] = metrics.mape(group[TARGET], group[OFFICIAL_COLUMN])
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("model")

    position = np.arange(len(table))
    width = 0.38
    fig, axis = plt.subplots(figsize=(7.4, 4.2))
    axis.bar(position - width / 2, table["model"], width, color=MODEL_COLOUR, label="Bu model")
    if "official" in table.columns:
        axis.bar(
            position + width / 2,
            table["official"],
            width,
            color=OFFICIAL_COLOUR,
            label="Resmi plan",
        )
    axis.set_xticks(position)
    axis.set_xticklabels(
        [f"{k}\n({d} gun)" for k, d in zip(table["kind"], table["days"], strict=True)]
    )
    axis.set_ylabel("MAPE (%)")
    axis.set_title("Gun tipine gore hata")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25, axis="y")
    return _finish(fig, (root or PATHS.images) / "gun_tipine_gore_hata.png")


def monthly_skill(
    predictions: pd.DataFrame,
    root: Path | None = None,
) -> Path:
    """Monthly MAPE for both forecasts, so the comparison is not one number."""
    frame = _primary(predictions).copy()
    if OFFICIAL_COLUMN not in frame.columns:
        raise KeyError("the official plan is needed for the skill figure")
    frame["month"] = pd.to_datetime(frame["target_date"]).dt.to_period("M").dt.to_timestamp()
    scored = frame.dropna(subset=[TARGET])
    rows = []
    short = []
    for month, group in scored.groupby("month"):
        if len(group) < MONTH_MIN_HOURS:
            short.append((month, len(group)))
            continue
        rows.append(
            {
                "month": month,
                "model": metrics.mape(group[TARGET], group[quantile_column(0.5)]),
                "official": metrics.mape(group[TARGET], group[OFFICIAL_COLUMN]),
            }
        )
    if short:
        logger.info(
            "left %d partial month(s) off the monthly figure: %s",
            len(short),
            ", ".join(f"{month:%Y-%m} ({hours} h)" for month, hours in short),
        )
    if not rows:
        raise ValueError("no month has enough scored hours to plot")
    table = pd.DataFrame(rows).sort_values("month")

    fig, axis = plt.subplots(figsize=FIGSIZE)
    axis.plot(table["month"], table["model"], color=MODEL_COLOUR, lw=1.7, label="Bu model (P50)")
    axis.plot(
        table["month"],
        table["official"],
        color=OFFICIAL_COLOUR,
        lw=1.4,
        ls="--",
        label="Resmi plan",
    )
    axis.fill_between(
        table["month"],
        table["model"],
        table["official"],
        where=table["model"] <= table["official"],
        color=MODEL_COLOUR,
        alpha=0.15,
    )
    axis.set_ylabel("MAPE (%)")
    axis.set_title("Aylik hata")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    return _finish(fig, (root or PATHS.images) / "aylik_hata.png")


def draw_all(
    predictions: pd.DataFrame,
    quantiles: Sequence[float],
    root: Path | None = None,
) -> list[Path]:
    """Every figure, skipping any that the data cannot support."""
    written: list[Path] = []
    for name, draw in (
        ("sample_week", lambda: sample_week(predictions, root=root)),
        ("reliability", lambda: reliability(predictions, quantiles, root=root)),
        ("error_by_hour", lambda: error_by_hour(predictions, root=root)),
        ("error_by_day_kind", lambda: error_by_day_kind(predictions, root=root)),
        ("monthly_skill", lambda: monthly_skill(predictions, root=root)),
    ):
        try:
            written.append(draw())
        except (KeyError, ValueError, IndexError) as error:
            logger.warning("skipped figure %s: %s", name, error)
    return written
