"""Build the feature matrix for one issuance, through the cutoff gate.

One function serves both training and production. That is the point: a
day-ahead model that builds its training features one way and its live
features another scores well in the backtest and disappoints in the morning,
and the difference is usually a lag that was available only in hindsight.
Every issuance here -- historical or today's -- goes through
``build_features``.

**What is gated, and why it is the requested timestamps.** The builders do not
merely check that their input frame predates the cutoff; they check the
instants they are about to *read*. Slicing an input proves only that the slice
was done, while asserting on ``hours - lag`` tests the lag arithmetic itself,
which is where the mistake actually lives.

**Why the shortest load lag is 48 hours.** The forecast is issued at 10:00 on
day D and realised consumption trails by two hours, so the newest known hour
is 08:00 on D. The target hours run 00:00..23:00 on D+1, between 16 and 39
hours after that. A 24-hour lag would be available for the early target hours
and missing for the late ones -- the most inviting trap in this problem,
because it looks like a lag and behaves like a leak. 48 hours clears the worst
case (39 h) with room to spare.

**Weather is national, weighted by consumption.** Eleven provinces are
averaged with the measured shares from :mod:`loadforecast.ingest.weights`. An
hour missing any province is dropped rather than renormalised over the rest:
Istanbul alone carries about 35% of the weight, so filling its absence with
the remaining provinces would quietly substitute Anatolian weather for the
national aggregate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from loadforecast.calendar.breaks import break_flags
from loadforecast.calendar.holidays import daily_calendar_features, load_calendar
from loadforecast.config import (
    CDD_BASE_C,
    HDD_BASE_C,
    ISTANBUL,
    PATHS,
    Settings,
    get_settings,
)
from loadforecast.features.cutoff import (
    assert_known,
    issuance_instant,
    latest_known_instant,
    target_date,
    target_hours_utc,
)
from loadforecast.ingest.storage import read_series
from loadforecast.ingest.weights import load_weights

#: Days before the *target* hour at which load is sampled. The smallest is 2
#: because day D is only partly observed at issuance; see the module
#: docstring. The weekly multiples carry the day-of-week shape.
LOAD_LAG_DAYS: tuple[int, ...] = (2, 3, 4, 7, 14, 21)

#: Windows, in hours, summarised backwards from the cutoff.
LOAD_WINDOW_HOURS: tuple[int, ...] = (24, 72, 168)

#: Same-weekday history behind the hour-of-week profile. Every entry is at
#: least seven days before the target, so all of it predates the cutoff.
SAME_WEEKDAY_WEEKS = 4

TS = "ts_utc"
TEMPERATURE = "temperature_2m"

#: An hour of national weather is only used when provinces holding at least
#: this much weight reported it. Set to 1.0: all eleven, no renormalisation.
REQUIRED_WEIGHT = 1.0
WEIGHT_TOLERANCE = 1e-6


class FeatureGapError(RuntimeError):
    """Raised when an issuance cannot be served from leakage-free inputs.

    Distinct from ``LeakageError``: this one says the honest input is absent,
    not that a dishonest one slipped in. A backtest driver is expected to
    catch it, skip the day and count it, because the alternative -- falling
    back to the archive -- is precisely the leak the project exists to avoid.
    """


def national_series(
    frame: pd.DataFrame,
    column: str = TEMPERATURE,
    weights: pd.Series | None = None,
) -> pd.Series:
    """Consumption-weighted national average of a per-province column.

    Hours whose reporting provinces do not carry the full weight come back as
    NaN, so a partially covered day is as visibly unusable as an empty one.
    That distinction matters here: the previous-runs product has two partial
    days on the edges of its outage, and averaging them would have passed
    silently.
    """
    weights = load_weights() if weights is None else weights
    if frame.empty:
        return pd.Series(dtype="float64", name=column)
    wide = frame.pivot_table(index=TS, columns="province", values=column, aggfunc="mean")
    shared = [name for name in wide.columns if name in weights.index]
    missing = sorted(set(weights.index) - set(shared))
    if missing:
        raise FeatureGapError(f"no weather rows for weighted province(s): {missing}")
    aligned = weights.loc[shared].astype("float64")
    present = wide[shared].notna()
    covered = present.mul(aligned, axis=1).sum(axis=1)
    weighted = wide[shared].mul(aligned, axis=1).sum(axis=1, skipna=True)
    result = weighted.where(covered >= REQUIRED_WEIGHT - WEIGHT_TOLERANCE)
    result.name = column
    return result.sort_index()


@dataclass(frozen=True, slots=True)
class FeatureInputs:
    """Series a build needs, loaded and aggregated once.

    Held as a value object because a backtest over two thousand issuances
    should read parquet and weight the provinces once, not once per day.
    """

    consumption: pd.Series
    forecast_temperature: pd.Series
    archive_temperature: pd.Series
    calendar: pd.DataFrame

    @classmethod
    def load(cls, root: Path | None = None, weights: pd.Series | None = None) -> FeatureInputs:
        raw = root or PATHS.raw
        weights = load_weights() if weights is None else weights
        consumption = read_series(raw / "epias", "consumption")
        if consumption.empty:
            raise FeatureGapError("no stored consumption; run the ingest first")

        # Both weather products are checked the way consumption is. An
        # absent one used to arrive here as an empty Series carrying a
        # RangeIndex, and the first comparison against the gate cutoff
        # failed with "'<=' not supported between instances of
        # numpy.ndarray and Timestamp" -- after an hour of ingest, and
        # saying nothing about which product was missing or why.
        #
        # archive is a model input, not only experiment data: it supplies
        # the observed temperature behind obs_temp_mean_24h and
        # obs_temp_lag_2d, both gated on weather_archive. It is dishonest
        # only as a *target-day* source, which is what the leakage
        # experiment measures; as a record of the past it is legitimate.
        products = {}
        for name in ("forecast", "archive"):
            series = national_series(read_series(raw / "weather", name), TEMPERATURE, weights)
            if series.empty:
                raise FeatureGapError(
                    f"no stored {name} weather; the feature matrix needs both the "
                    "forecast and archive products -- run "
                    f"`loadforecast ingest weather {name}` first"
                )
            products[name] = series

        return cls(
            consumption=consumption.set_index(TS)["consumption_mwh"].sort_index(),
            forecast_temperature=products["forecast"],
            archive_temperature=products["archive"],
            calendar=load_calendar(),
        )


def _gate(
    stamps: pd.DatetimeIndex,
    source: str,
    issue_date: date,
    settings: Settings | None = None,
) -> None:
    """Assert that every instant a builder is about to read was published."""
    assert_known(pd.DataFrame({TS: stamps}), source, issue_date, settings=settings)


def calendar_block(issue_date: date, calendar: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly calendar features for the target day.

    Built from the local day, never from the UTC instant: a holiday is a
    statement about Turkish wall-clock time, and so is an hour-of-day effect.
    """
    target = target_date(issue_date)
    hours = target_hours_utc(issue_date)
    local = hours.tz_convert(ISTANBUL)
    daily = daily_calendar_features(target, target, calendar).iloc[0]

    frame = pd.DataFrame({TS: hours})
    frame["hour_local"] = local.hour
    frame["day_of_week"] = local.day_of_week
    frame["month"] = local.month
    frame["is_weekend"] = (local.day_of_week >= 5).astype("int8")
    # Cyclical encodings so hour 23 sits beside hour 0 instead of 23 units
    # away, which a tree would otherwise have to rediscover at every split.
    frame["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    frame["doy_sin"] = np.sin(2 * np.pi * local.day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * local.day_of_year / 365.25)
    for name in (
        "is_holiday",
        "is_half_day",
        "block_length",
        "position_in_block",
        "days_to_holiday",
        "days_from_holiday",
        "is_ramadan",
    ):
        frame[name] = daily[name]
    frame["holiday_type"] = str(daily["holiday_type"])
    for name, value in break_flags(target).items():
        frame[name] = value
    # A DST transition makes the local day 23 or 25 hours long; the model is
    # told rather than left to infer it from a short row count.
    frame["day_hour_count"] = len(hours)
    return frame


def load_lag_block(
    consumption: pd.Series,
    issue_date: date,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Lagged and windowed consumption features, every read gated."""
    settings = settings or get_settings()
    cutoff = latest_known_instant("consumption", issue_date, settings)
    hours = target_hours_utc(issue_date)
    frame = pd.DataFrame({TS: hours})

    for days in LOAD_LAG_DAYS:
        stamps = pd.DatetimeIndex(hours - pd.Timedelta(days=days))
        _gate(stamps, "consumption", issue_date, settings)
        frame[f"load_lag_{days}d"] = consumption.reindex(stamps).to_numpy()

    # Windows end at the cutoff, so each issuance summarises exactly what it
    # could see. The value is constant across the target day, which is
    # correct: it describes the state of the system at decision time.
    for window in LOAD_WINDOW_HOURS:
        tail = consumption.loc[
            (consumption.index > cutoff - pd.Timedelta(hours=window))
            & (consumption.index <= cutoff)
        ]
        frame[f"load_mean_{window}h"] = float(tail.mean()) if len(tail) else np.nan
        frame[f"load_max_{window}h"] = float(tail.max()) if len(tail) else np.nan
        frame[f"load_min_{window}h"] = float(tail.min()) if len(tail) else np.nan

    stacked = []
    for week in range(1, SAME_WEEKDAY_WEEKS + 1):
        stamps = pd.DatetimeIndex(hours - pd.Timedelta(days=7 * week))
        _gate(stamps, "consumption", issue_date, settings)
        stacked.append(consumption.reindex(stamps).to_numpy())
    # Averaged by hand rather than with ``nanmean`` so that an hour with no
    # same-weekday history at all yields NaN quietly instead of a runtime
    # warning. NaN is the honest answer there, and the gradient-boosted
    # models take it natively; the report counts how many occur.
    stack = np.vstack(stacked)
    present = np.isfinite(stack).sum(axis=0)
    totals = np.where(np.isfinite(stack), stack, 0.0).sum(axis=0)
    frame["load_same_hour_weekly_mean"] = np.where(
        present > 0, totals / np.maximum(present, 1), np.nan
    )
    return frame


def weather_block(
    forecast_temperature: pd.Series,
    archive_temperature: pd.Series,
    issue_date: date,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Target-day weather from the forecast product, lags from the archive.

    The split is the whole leakage argument in one function: the target day
    must come from something produced in advance, while days at or before D
    are already observed by issuance and may come from actuals.
    """
    settings = settings or get_settings()
    hours = target_hours_utc(issue_date)
    frame = pd.DataFrame({TS: hours})

    _gate(hours, "weather_forecast", issue_date, settings)
    temperature = forecast_temperature.reindex(hours)
    absent = int(temperature.isna().sum())
    if absent:
        raise FeatureGapError(
            f"target day {target_date(issue_date)} is missing {absent} of "
            f"{len(hours)} leakage-free temperature hours; falling back to the "
            "archive would leak, so this issuance cannot be served"
        )
    frame["fc_temperature"] = temperature.to_numpy()
    frame["fc_hdd"] = (HDD_BASE_C - frame["fc_temperature"]).clip(lower=0.0)
    frame["fc_cdd"] = (frame["fc_temperature"] - CDD_BASE_C).clip(lower=0.0)

    cutoff = latest_known_instant("weather_archive", issue_date, settings)
    observed = archive_temperature.loc[archive_temperature.index <= cutoff]
    recent = observed.loc[observed.index > cutoff - pd.Timedelta(hours=24)]
    frame["obs_temp_mean_24h"] = float(recent.mean()) if len(recent) else np.nan
    # Same local hour two days before the target, so it clears the cutoff for
    # every hour of the day rather than only the early ones.
    lagged = pd.DatetimeIndex(hours - pd.Timedelta(days=2))
    _gate(lagged, "weather_archive", issue_date, settings)
    frame["obs_temp_lag_2d"] = archive_temperature.reindex(lagged).to_numpy()
    return frame


def build_features(
    issue_date: date,
    inputs: FeatureInputs,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Feature matrix for one issuance: a row per target local hour.

    The same call serves a backtest issuance and this morning's run, which is
    the only reliable way to keep the two identical.
    """
    settings = settings or get_settings()
    if issue_date < settings.model_start_date:
        raise FeatureGapError(
            f"{issue_date} precedes model_start_date {settings.model_start_date}; "
            "leakage-free target-day temperature does not exist before it"
        )
    frame = calendar_block(issue_date, inputs.calendar)
    for block in (
        load_lag_block(inputs.consumption, issue_date, settings),
        weather_block(
            inputs.forecast_temperature,
            inputs.archive_temperature,
            issue_date,
            settings,
        ),
    ):
        frame = frame.merge(block, on=TS, how="left", validate="one_to_one")
    frame.insert(1, "issue_date", issue_date)
    frame.insert(2, "issuance_utc", issuance_instant(issue_date, settings))
    frame.insert(3, "target_date", target_date(issue_date))
    return frame


def issuance_dates(start: date, end: date, settings: Settings | None = None) -> list[date]:
    """Every issuance day in a window, from ``model_start_date`` onward."""
    settings = settings or get_settings()
    first = max(start, settings.model_start_date)
    return [first + timedelta(days=offset) for offset in range((end - first).days + 1)]


def build_matrix(
    issue_dates: list[date],
    inputs: FeatureInputs,
    settings: Settings | None = None,
) -> tuple[pd.DataFrame, dict[date, str]]:
    """Stack many issuances, reporting the days that could not be served.

    Returns the matrix and a mapping of skipped issuance date to reason. The
    skips are returned rather than logged because the count belongs in the
    backtest report: a silently shorter evaluation window is how an honest
    pipeline starts flattering itself.
    """
    settings = settings or get_settings()
    frames: list[pd.DataFrame] = []
    skipped: dict[date, str] = {}
    for issue_date in issue_dates:
        try:
            frames.append(build_features(issue_date, inputs, settings))
        except FeatureGapError as error:
            skipped[issue_date] = str(error)
    matrix = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[TS, "issue_date"])
    )
    return matrix, skipped


def attach_target(matrix: pd.DataFrame, consumption: pd.Series) -> pd.DataFrame:
    """Add realised consumption as ``target_mwh`` for training and scoring.

    Kept apart from the feature builders on purpose. The target is the one
    column that legitimately comes from after the issuance, so it is joined by
    a function that does not pretend to be gated.
    """
    result = matrix.copy()
    result["target_mwh"] = consumption.reindex(pd.DatetimeIndex(matrix[TS])).to_numpy()
    return result


#: Columns that identify a row rather than describe it; models drop these.
ID_COLUMNS: tuple[str, ...] = (TS, "issue_date", "issuance_utc", "target_date")
TARGET_COLUMN = "target_mwh"


def feature_columns(matrix: pd.DataFrame) -> list[str]:
    """Model inputs: everything that is neither an identifier nor the target."""
    excluded = set(ID_COLUMNS) | {TARGET_COLUMN}
    return [name for name in matrix.columns if name not in excluded]


__all__ = [
    "ID_COLUMNS",
    "LOAD_LAG_DAYS",
    "TARGET_COLUMN",
    "FeatureGapError",
    "FeatureInputs",
    "attach_target",
    "build_features",
    "build_matrix",
    "calendar_block",
    "feature_columns",
    "issuance_dates",
    "load_lag_block",
    "national_series",
    "weather_block",
]
