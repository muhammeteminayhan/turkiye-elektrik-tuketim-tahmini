"""Open-Meteo ingestion: three weather products with different leakage status.

The distinction between them is the point of the weather experiment, so it is
spelled out here rather than buried in a notebook. All three were probed live
before this module was written; none of the dates below come from memory.

``archive``
    ERA5 reanalysis from ``archive-api``. These are *actuals*. Feeding them to
    a day-ahead model is leakage; they exist here as the optimistic upper
    bound. Verified complete for all four variables back to 2016-01-01.
    Published with a documented five-day delay.

``analysis``
    ``historical-forecast-api``. The docs describe it as each model run's
    first few hours stitched into one series, which "closely tracks actual
    conditions because each run is initialised from real measurements", and
    state it is "not suitable for lead-time-specific questions". So it is
    near-actual rather than a day-ahead forecast -- a subtle trap, because the
    name suggests otherwise. Verified available from at least 2021-01-01.

``forecast``
    ``previous-runs-api`` with the ``_previous_dayN`` suffix, which the docs
    define as "the value that was predicted N x 24 hours before valid time".
    This is the only product with a fixed, auditable lead time, so it is the
    one a leakage-free model may use.

Why lead day 2 and not day 1. Issuance is 10:00 local on day D for the 24
hours of D+1. ``_previous_day1`` is 24 h before each valid hour: D 00:00 for
target 00:00, but D 23:00 for target 23:00 -- thirteen hours *after* the
cutoff, so it leaks the evening hours. ``_previous_day2`` is 48 h before every
valid hour, never later than D-1 23:00, which is safely before the cutoff for
all 24 targets.

Measured ``previous-runs`` coverage (one request per day, Istanbul):

===========================================  ==========================
``temperature_2m_previous_day2``             from 2021-03-25
the other three variables                    from 2024-01-21
no data at all for any variable              2023-12-30 .. 2024-01-19
===========================================  ==========================
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from loadforecast.config import (
    CDD_BASE_C,
    HDD_BASE_C,
    PATHS,
    PROVINCES,
    WEATHER_HOURLY_VARIABLES,
    Province,
    Settings,
    get_settings,
)
from loadforecast.ingest.storage import TS_COLUMN, missing_ranges, stored_local_dates, write_series
from loadforecast.timeutils import local_day_bounds_utc

logger = logging.getLogger(__name__)

PROVINCE_COLUMN = "province"
WEATHER_KEY_COLUMNS = (TS_COLUMN, PROVINCE_COLUMN)

#: Open-Meteo asks that any display of its data carry this credit, and the
#: data are CC BY 4.0. Rendered into the README by the reporting layer.
ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"


@dataclass(frozen=True, slots=True)
class WeatherSource:
    """One Open-Meteo product and whether a day-ahead model may use it."""

    name: str
    url: str
    leakage_free: bool
    description: str


SOURCES: dict[str, WeatherSource] = {
    "archive": WeatherSource(
        name="archive",
        url="https://archive-api.open-meteo.com/v1/archive",
        leakage_free=False,
        description="ERA5 reanalysis actuals; comparison upper bound only.",
    ),
    "analysis": WeatherSource(
        name="analysis",
        url="https://historical-forecast-api.open-meteo.com/v1/forecast",
        leakage_free=False,
        description="Stitched first hours of each run; near-actual, not day-ahead.",
    ),
    "forecast": WeatherSource(
        name="forecast",
        url="https://previous-runs-api.open-meteo.com/v1/forecast",
        leakage_free=True,
        description="Fixed lead time via _previous_dayN; the honest forecast input.",
    ),
}


def request_variables(source: WeatherSource, lead_days: int) -> dict[str, str]:
    """Map the API's variable names to our canonical ones for one source."""
    if not source.leakage_free:
        return {name: name for name in WEATHER_HOURLY_VARIABLES}
    return {f"{name}_previous_day{lead_days}": name for name in WEATHER_HOURLY_VARIABLES}


class OpenMeteoClient:
    """Polite HTTP client for Open-Meteo: throttled, retried, keyless.

    No API key is used: the free tier needs none for non-commercial use, and
    the commercial host is deliberately not contacted.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._http = httpx.Client(timeout=120.0)
        self._last_call_at = 0.0

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OpenMeteoClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _throttle(self) -> None:
        gap = self._settings.openmeteo_min_interval_s - (time.monotonic() - self._last_call_at)
        if gap > 0:
            time.sleep(gap)

    def get_hourly(self, url: str, params: dict[str, object]) -> dict[str, list]:
        """One hourly request, returning the ``hourly`` block of the payload."""
        for attempt in Retrying(
            stop=stop_after_attempt(self._settings.openmeteo_max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=60),
            retry=retry_if_exception_type((httpx.HTTPError, httpx.HTTPStatusError)),
            reraise=True,
        ):
            with attempt:
                self._throttle()
                try:
                    response = self._http.get(url, params=params)
                    response.raise_for_status()
                finally:
                    self._last_call_at = time.monotonic()
        payload = response.json()
        return payload.get("hourly") or {}


def _chunk_frame(
    client: OpenMeteoClient,
    source: WeatherSource,
    province: Province,
    start: date,
    end: date,
    lead_days: int,
) -> pd.DataFrame:
    """Hourly rows for one province over one request window."""
    mapping = request_variables(source, lead_days)
    # Open-Meteo with timezone=UTC returns the 24 hours of each *UTC* day, but
    # a Turkish local day straddles two UTC days (and 23 or 25 of them during
    # the DST era). Pad the request by a day on each side so the local-day
    # filter below never clips an edge hour.
    hourly = client.get_hourly(
        source.url,
        {
            "latitude": province.latitude,
            "longitude": province.longitude,
            "start_date": (start - timedelta(days=1)).isoformat(),
            "end_date": (end + timedelta(days=1)).isoformat(),
            "hourly": ",".join(mapping),
            "timezone": "UTC",
        },
    )
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame(columns=[*WEATHER_KEY_COLUMNS, *WEATHER_HOURLY_VARIABLES])

    # timezone=UTC, so the timestamps carry no offset and utc=True is exact.
    frame = pd.DataFrame(
        {
            TS_COLUMN: pd.to_datetime(pd.Series(times), utc=True),
            PROVINCE_COLUMN: province.name,
        }
    )
    for api_name, canonical in mapping.items():
        frame[canonical] = pd.to_numeric(pd.Series(hourly.get(api_name) or [None] * len(times)))

    lower, _ = local_day_bounds_utc(start)
    _, upper = local_day_bounds_utc(end)
    frame = frame[(frame[TS_COLUMN] >= lower) & (frame[TS_COLUMN] < upper)]
    return frame.sort_values(TS_COLUMN, ignore_index=True)


def ingest_weather(
    source_name: str,
    start: date,
    end: date,
    *,
    provinces: Sequence[Province] = PROVINCES,
    client: OpenMeteoClient | None = None,
    root: Path | None = None,
    settings: Settings | None = None,
    revision_days: int = 2,
) -> dict[str, object]:
    """Fetch the missing days of one weather product for every province.

    Incremental and idempotent on ``(ts_utc, province)``: re-running fetches
    only the gaps plus a short revision window and leaves stored rows intact.
    """
    if source_name not in SOURCES:
        raise KeyError(f"unknown source {source_name!r}; known: {sorted(SOURCES)}")
    source = SOURCES[source_name]
    settings = settings or get_settings()
    root = root or (PATHS.raw / "weather")
    owns_client = client is None
    client = client or OpenMeteoClient(settings)

    series_name = source.name
    chunks = missing_ranges(
        stored_local_dates(root, series_name),
        start,
        end,
        chunk_days=settings.openmeteo_chunk_days,
        revision_days=revision_days,
    )
    summary: dict[str, object] = {
        "source": source.name,
        "leakage_free": source.leakage_free,
        "lead_days": settings.weather_lead_days if source.leakage_free else None,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "requests": 0,
        "rows": 0,
    }

    try:
        collected: list[pd.DataFrame] = []
        for chunk_start, chunk_end in chunks:
            for province in provinces:
                frame = _chunk_frame(
                    client, source, province, chunk_start, chunk_end, settings.weather_lead_days
                )
                summary["requests"] = int(summary["requests"]) + 1
                if not frame.empty:
                    collected.append(frame)
            logger.info(
                "weather/%s %s..%s: %d provinces fetched",
                source.name,
                chunk_start,
                chunk_end,
                len(provinces),
            )
        if collected:
            merged = pd.concat(collected, ignore_index=True)
            summary["rows"] = len(merged)
            write_series(merged, root, series_name, key_columns=WEATHER_KEY_COLUMNS)
    finally:
        if owns_client:
            client.close()

    return summary


def weighted_national(
    long_frame: pd.DataFrame,
    weights: pd.Series,
    *,
    variables: Sequence[str] = WEATHER_HOURLY_VARIABLES,
) -> pd.DataFrame:
    """Collapse per-province weather into one national series.

    ``weights`` is indexed by province name and need not sum to one; it is
    renormalised over the provinces actually present at each instant, so a
    province with a gap does not silently drag the national value down.
    """
    if long_frame.empty:
        return pd.DataFrame(columns=[TS_COLUMN, *variables])

    frame = long_frame.copy()
    frame["_weight"] = frame[PROVINCE_COLUMN].map(weights).astype("float64")
    if frame["_weight"].isna().all():
        raise ValueError("no province in the frame matches the supplied weights")

    out = {}
    for variable in variables:
        valid = frame[[TS_COLUMN, variable, "_weight"]].dropna()
        numerator = (valid[variable] * valid["_weight"]).groupby(valid[TS_COLUMN]).sum()
        denominator = valid["_weight"].groupby(valid[TS_COLUMN]).sum()
        out[variable] = numerator / denominator.where(denominator > 0)

    national = pd.DataFrame(out)
    national.index.name = TS_COLUMN
    return national.reset_index().sort_values(TS_COLUMN, ignore_index=True)


def add_degree_hours(
    frame: pd.DataFrame,
    *,
    temperature_column: str = "temperature_2m",
    hdd_base: float = HDD_BASE_C,
    cdd_base: float = CDD_BASE_C,
) -> pd.DataFrame:
    """Append heating and cooling degree hours.

    Degree *hours*, not degree days: the model predicts hourly load, so the
    daily aggregate would throw away exactly the within-day shape we need.
    """
    temperature = frame[temperature_column]
    return frame.assign(
        hdd=(hdd_base - temperature).clip(lower=0.0),
        cdd=(temperature - cdd_base).clip(lower=0.0),
    )
