"""The single place that answers "was this known when the forecast was issued?"

Every feature in this project passes through here. That is deliberate: a
day-ahead load model is easy to make look excellent by accident, and almost
every way of doing so is a variant of using a number that did not exist yet.
Scattering the check through the feature code means each new feature is a
fresh chance to get it wrong, so the rule lives in one module with one test
suite and the feature builders ask it rather than reimplement it.

The gate does not trust what a data source hands back. That is not paranoia:
Open-Meteo's *archive* API, measured on 2026-12-03 at 12:43 UTC, returned
filled temperatures for 23:00 UTC the same day -- ten hours into the future.
An API's range says what it will answer, not what was knowable.

Three publication shapes cover every source here:

``RollingFeed``
    Published continuously, trailing real time by a measured lag. Realised
    consumption and the balancing price work this way, as do weather
    actuals.

``DailyBatch``
    The whole of day D+1 appears at one local clock time on day D. The
    market clearing price works this way, announced at 14:00 after the 12:30
    bid deadline -- which is why a D+1 price is *not* an input to a 10:00
    forecast, however tempting its correlation with demand.

``FixedLeadForecast``
    A forecast with a known lead, so a value for a future hour is legitimate
    precisely because it was produced that far ahead. This is the only shape
    that may supply target-day features.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import pandas as pd

from loadforecast.config import ISTANBUL, UTC, Settings, get_settings
from loadforecast.ingest.epias import SERIES
from loadforecast.timeutils import local_day_bounds_utc


class LeakageError(AssertionError):
    """A feature was built from data that did not exist at issuance."""


#: Sources whose values may describe the target day. Anything else is an
#: actual, and an actual for a future hour is leakage by definition.
TARGET_DAY_SOURCES = ("weather_forecast",)


@dataclass(frozen=True, slots=True)
class RollingFeed:
    """Trails real time by ``lag_hours``, measured against the live API."""

    lag_hours: float

    def latest_known(self, issuance_utc: pd.Timestamp) -> pd.Timestamp:
        # The lag is measured from the timestamp that labels the hour, which
        # is how it was observed, so it is applied the same way here.
        return issuance_utc - pd.Timedelta(hours=self.lag_hours)


@dataclass(frozen=True, slots=True)
class DailyBatch:
    """All of day D+1 lands at ``publication_time_local`` on day D."""

    publication_time_local: time

    def latest_known(self, issuance_utc: pd.Timestamp) -> pd.Timestamp:
        issuance_local = issuance_utc.tz_convert(ISTANBUL)
        published_today = issuance_local.time() >= self.publication_time_local
        # Before the batch lands, the newest complete day is the current one;
        # after it, tomorrow is available too.
        newest_day = issuance_local.date() + timedelta(days=1 if published_today else 0)
        _, upper = local_day_bounds_utc(newest_day)
        return upper - pd.Timedelta(hours=1)


@dataclass(frozen=True, slots=True)
class FixedLeadForecast:
    """Produced ``lead_days`` before the hour it describes."""

    lead_days: int

    def latest_known(self, issuance_utc: pd.Timestamp) -> pd.Timestamp:
        return issuance_utc + pd.Timedelta(days=self.lead_days)


Rule = RollingFeed | DailyBatch | FixedLeadForecast


def build_rules(settings: Settings | None = None) -> dict[str, Rule]:
    """Publication rule per source, driven by the measured registry values."""
    settings = settings or get_settings()
    rules: dict[str, Rule] = {}
    for name, series in SERIES.items():
        if series.publication_time_local is not None:
            rules[name] = DailyBatch(series.publication_time_local)
        elif series.publication_lag_hours is not None:
            rules[name] = RollingFeed(series.publication_lag_hours)
        else:
            raise ValueError(
                f"series {name!r} declares no publication behaviour; the cutoff "
                "gate cannot guess it"
            )

    # Weather actuals are clamped to the issuance instant rather than trusted:
    # both archive and historical-forecast answer with model output for hours
    # that have not happened yet.
    rules["weather_archive"] = RollingFeed(0.0)
    rules["weather_analysis"] = RollingFeed(0.0)
    rules["weather_forecast"] = FixedLeadForecast(settings.weather_lead_days)
    return rules


def issuance_instant(issue_date: date, settings: Settings | None = None) -> pd.Timestamp:
    """The UTC instant at which the forecast for ``issue_date + 1`` is issued.

    The issuance time is a Turkish wall clock, so it is built in Istanbul and
    converted. Doing the arithmetic in UTC instead would drift by an hour for
    every date before Turkey settled on permanent UTC+3 in 2016.
    """
    settings = settings or get_settings()
    local = datetime.combine(issue_date, settings.issuance_time_local, tzinfo=ISTANBUL)
    return pd.Timestamp(local).tz_convert(UTC)


def target_date(issue_date: date) -> date:
    """The day being forecast: always the day after issuance."""
    return issue_date + timedelta(days=1)


def target_hours_utc(issue_date: date) -> pd.DatetimeIndex:
    """Every hour of the target local day, as UTC instants.

    Length is 23, 24 or 25, because the target is a *local* day.
    """
    lower, upper = local_day_bounds_utc(target_date(issue_date))
    return pd.date_range(lower, upper, freq="h", inclusive="left", tz=UTC)


def latest_known_instant(
    source: str,
    issue_date: date,
    settings: Settings | None = None,
) -> pd.Timestamp:
    """Newest hour of ``source`` a forecast issued on ``issue_date`` may read."""
    settings = settings or get_settings()
    rules = build_rules(settings)
    if source not in rules:
        raise KeyError(f"unknown source {source!r}; known: {sorted(rules)}")
    return rules[source].latest_known(issuance_instant(issue_date, settings))


def known_mask(
    timestamps: pd.Series | pd.DatetimeIndex,
    source: str,
    issue_date: date,
    settings: Settings | None = None,
) -> pd.Series:
    """Boolean mask of the timestamps that were available at issuance."""
    cutoff = latest_known_instant(source, issue_date, settings)
    values = pd.Series(pd.DatetimeIndex(timestamps), dtype="object").astype(
        pd.DatetimeTZDtype(tz="UTC")
    )
    return values <= cutoff


def assert_known(
    frame: pd.DataFrame,
    source: str,
    issue_date: date,
    *,
    column: str = "ts_utc",
    settings: Settings | None = None,
) -> None:
    """Raise if ``frame`` holds anything ``source`` had not published yet.

    Called by the feature builders on their inputs, so a leak fails loudly at
    the point it is introduced instead of showing up as a suspiciously good
    backtest score.
    """
    if frame.empty:
        return
    cutoff = latest_known_instant(source, issue_date, settings)
    offending = frame.loc[frame[column] > cutoff, column]
    if not offending.empty:
        raise LeakageError(
            f"{len(offending)} row(s) of {source!r} are newer than the "
            f"{issue_date} cutoff {cutoff.isoformat()}; first offender "
            f"{offending.iloc[0].isoformat()}"
        )
