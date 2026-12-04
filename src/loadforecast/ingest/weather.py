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
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from loadforecast.config import (
    CDD_BASE_C,
    HDD_BASE_C,
    PATHS,
    PROVINCES,
    UTC,
    WEATHER_HOURLY_VARIABLES,
    Province,
    Settings,
    get_settings,
)
from loadforecast.ingest.storage import TS_COLUMN, missing_ranges, stored_local_dates, write_series
from loadforecast.timeutils import local_day_bounds_utc

logger = logging.getLogger(__name__)


class OpenMeteoRequestError(RuntimeError):
    """A request Open-Meteo rejected on its merits, so retrying cannot help."""


class OpenMeteoRateLimitError(RuntimeError):
    """The request was fine but arrived too fast; waiting fixes it."""


#: 4xx codes that describe timing rather than a malformed request. Everything
#: else in the 4xx range is a verdict on the request itself.
RETRYABLE_STATUS: frozenset[int] = frozenset({408, 429})


#: Open-Meteo answers a bad request with ``{"error": true, "reason": "..."}``.
#: The reason names the offending parameter and its allowed range, which is
#: the one thing worth keeping out of the response.
_REASON_KEY = "reason"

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
    #: Whether the product accepts an ``end_date`` after today. Measured, not
    #: assumed: the archive answers 400 with "out of allowed range from
    #: 1940-01-01 to <today>", while both forecast products serve future days.
    accepts_future_end_date: bool
    #: First date the product serves, read from that same 400 message. The two
    #: forecast products begin exactly at 2016-01-01, which is also this
    #: project's data start, so the local-day padding would ask for a day they
    #: do not have.
    earliest_date: date


SOURCES: dict[str, WeatherSource] = {
    "archive": WeatherSource(
        name="archive",
        url="https://archive-api.open-meteo.com/v1/archive",
        leakage_free=False,
        description="ERA5 reanalysis actuals; comparison upper bound only.",
        accepts_future_end_date=False,
        earliest_date=date(1940, 1, 1),
    ),
    "analysis": WeatherSource(
        name="analysis",
        url="https://historical-forecast-api.open-meteo.com/v1/forecast",
        leakage_free=False,
        description="Stitched first hours of each run; near-actual, not day-ahead.",
        accepts_future_end_date=True,
        # Measured like the forecast product below: 2016 comes back with
        # rows and no readings at all. Experiment-only, so this costs the
        # daily run nothing, but the same wrong assumption was here too.
        earliest_date=date(2017, 1, 1),
    ),
    "forecast": WeatherSource(
        name="forecast",
        url="https://previous-runs-api.open-meteo.com/v1/forecast",
        leakage_free=True,
        description="Fixed lead time via _previous_dayN; the honest forecast input.",
        accepts_future_end_date=True,
        # Measured, not assumed: the previous-runs endpoint answers for
        # earlier dates but returns no temperature before this day. The
        # stored 2016-2020 partitions hold 482,295 rows and zero readings.
        # Left at 2016-01-01 the ingest spent about an hour of a
        # rate-limited budget fetching five years of nothing, which is how
        # the first run on GitHub Actions hit its timeout.
        earliest_date=date(2021, 3, 25),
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
        """One hourly request, returning the ``hourly`` block of the payload.

        Most 4xx answers mean the request itself is wrong -- an out-of-range
        date, an unknown variable -- so they raise ``OpenMeteoRequestError``
        and are never retried: spending five backoff attempts on a verdict
        that will not change only hides the API's own explanation. The
        exceptions are 408 and 429, which describe timing rather than the
        request, and are retried with a backoff long enough to outlast a
        minutely budget.
        """
        for attempt in Retrying(
            stop=stop_after_attempt(max(self._settings.openmeteo_max_retries, 8)),
            # A minutely budget resets within a minute, so the backoff has to
            # be able to outlast one: 5s, 10s, 20s ... up to two minutes.
            wait=wait_exponential(multiplier=2, min=5, max=120),
            retry=retry_if_exception_type((httpx.HTTPError, OpenMeteoRateLimitError)),
            reraise=True,
        ):
            with attempt:
                self._throttle()
                try:
                    response = self._http.get(url, params=params)
                    status = response.status_code
                    if status in RETRYABLE_STATUS:
                        raise OpenMeteoRateLimitError(f"{status} {_describe_rejection(response)}")
                    if 400 <= status < 500:
                        raise OpenMeteoRequestError(f"{status} {_describe_rejection(response)}")
                    response.raise_for_status()
                finally:
                    self._last_call_at = time.monotonic()
        payload = response.json()
        return payload.get("hourly") or {}


def _describe_rejection(response: httpx.Response) -> str:
    """The API's own explanation for a rejected request, if it gave one."""
    try:
        payload = response.json()
    except ValueError:
        return response.text[:200].strip() or "no reason given"
    reason = payload.get(_REASON_KEY) if isinstance(payload, dict) else None
    return str(reason) if reason else "no reason given"


def _clamp_end_date(requested: date, source: WeatherSource) -> date:
    """Hold ``end_date`` inside the window the product will serve.

    The local-day padding pushes the final chunk one day past ``end``, which
    the archive rejects outright. Clamping in UTC rather than Istanbul time is
    deliberate: an Istanbul date can be a day ahead of the UTC one for three
    hours each night, and that is exactly when the clamp would stop working.
    """
    if source.accepts_future_end_date:
        return requested
    return min(requested, datetime.now(UTC).date())


def _clamp_start_date(requested: date, source: WeatherSource) -> date:
    """Hold ``start_date`` inside the window the product will serve.

    Costs the first local day its leading UTC hours when the range starts on
    the product's own first date; the quality report measures that rather than
    hiding it.
    """
    return max(requested, source.earliest_date)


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
    request_start = _clamp_start_date(start - timedelta(days=1), source)
    request_end = _clamp_end_date(end + timedelta(days=1), source)
    hourly = client.get_hourly(
        source.url,
        {
            "latitude": province.latitude,
            "longitude": province.longitude,
            "start_date": request_start.isoformat(),
            "end_date": request_end.isoformat(),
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
        values = pd.Series(hourly.get(api_name) or [None] * len(times))
        # Humidity and cloud cover arrive as integer percentages; store every
        # variable as float64 so the parquet dtype does not vary by variable.
        frame[canonical] = pd.to_numeric(values, errors="coerce").astype("float64")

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

    # Narrow the window to what the product can serve before the chunks are
    # built, not per request. _chunk_frame clamps only the request start, so
    # a window lying wholly before the first date became start > end, which
    # Open-Meteo answers with "400 End-date must be larger or equals than
    # start-date". Harmless while earliest_date equalled the project data
    # start; a real failure the moment the measured dates moved it later.
    # Clamping here also stops missing_ranges reporting gaps that can never
    # be filled, which is what made the ingest refetch them every run.
    requested_start = start
    start = max(start, source.earliest_date)
    if start > end:
        logger.info(
            "weather/%s: nothing to fetch, %s..%s ends before the product starts (%s)",
            source.name,
            requested_start,
            end,
            source.earliest_date,
        )
        if owns_client:
            client.close()
        return {
            "source": source.name,
            "leakage_free": source.leakage_free,
            "lead_days": settings.weather_lead_days if source.leakage_free else None,
            "start": requested_start.isoformat(),
            "end": end.isoformat(),
            "requests": 0,
            "rows": 0,
            "skipped_before_product_start": source.earliest_date.isoformat(),
        }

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
        "requested_start": requested_start.isoformat(),
        "requests": 0,
        "rows": 0,
    }

    try:
        # Written per chunk, not once at the end: a chunk is 11 provinces of
        # requests, and losing every earlier chunk because the last one was
        # rejected is a long re-download for nothing. Each write merges on
        # (ts_utc, province), so partial progress is resumable rather than
        # duplicated.
        for chunk_start, chunk_end in chunks:
            collected: list[pd.DataFrame] = []
            for province in provinces:
                frame = _chunk_frame(
                    client, source, province, chunk_start, chunk_end, settings.weather_lead_days
                )
                summary["requests"] = int(summary["requests"]) + 1
                if not frame.empty:
                    collected.append(frame)
            if not collected:
                logger.info(
                    "weather/%s %s..%s: no rows returned", source.name, chunk_start, chunk_end
                )
                continue
            merged = pd.concat(collected, ignore_index=True)
            summary["rows"] = int(summary["rows"]) + len(merged)
            write_series(merged, root, series_name, key_columns=WEATHER_KEY_COLUMNS)
            logger.info(
                "weather/%s %s..%s: %d provinces, %d rows written",
                source.name,
                chunk_start,
                chunk_end,
                len(provinces),
                len(merged),
            )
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
