"""EPIAS Transparency Platform ingestion.

Every behaviour encoded below was verified against ``swagger.json`` v1.20.1
and against live responses, not taken from memory:

* Authentication uses a TGT with a two-hour lifetime. ``eptr2`` caches and
  reuses it, so one client is built per process.
* A 366-day request is accepted; a 400-day request is rejected with HTTP 400.
  No limit is documented, so requests are chunked well inside the measured one.
* Timestamps carry the offset that applied at the time (``+02:00`` before
  September 2016, ``+03:00`` after), so parsing *with* the offset yields the
  correct UTC instant right across the daylight-saving era. Measured on live
  data: January 2016 returns ``+02:00``, January 2017 returns ``+03:00``.
* The returned window does not always match the requested one. On DST-era
  requests ``rt-cons`` omitted the final day, ``load-plan`` began an hour
  early and ``mcp``/``smp`` began a full day early. Responses are therefore
  filtered to the requested local days rather than trusted.
* On 2016-03-27 -- the 23-hour spring-forward day -- EPIAS returned 24 rows:
  one duplicate instant and one row carrying 0.00 MWh. National load is never
  zero, so zero means missing for the load series (but not for prices, which
  can legitimately settle at zero).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path

import pandas as pd
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from loadforecast.config import ISTANBUL, PATHS, Settings, get_settings
from loadforecast.ingest.storage import TS_COLUMN, missing_ranges, stored_local_dates, write_series
from loadforecast.timeutils import local_day_bounds_utc, parse_epias_timestamps

logger = logging.getLogger(__name__)

#: Days of already-stored data re-requested on every run, because EPIAS
#: revises recently published values.
DEFAULT_REVISION_DAYS = 7

#: Status codes that mean "this request will never succeed", so retrying them
#: only burns the rate budget.
NON_RETRYABLE_MARKERS = ("400", "401", "403", "404")


class EpiasCredentialsError(RuntimeError):
    """Raised when EPIAS_USERNAME / EPIAS_PASSWORD are not configured."""


class EpiasRequestError(RuntimeError):
    """An EPIAS call failed, with the account identifiers stripped out."""


#: Fields EPIAS echoes back inside error bodies that identify the account or
#: the machine. A 400 response carries the account e-mail address in
#: ``userName`` and the caller's address in ``clientIp``.
SENSITIVE_ERROR_KEYS = ("userName", "clientIp", "hostName")


def sanitize_error(message: str) -> str:
    """Redact account identifiers from an EPIAS error body.

    The daily workflow runs in a public repository, so an unhandled traceback
    would publish the account's e-mail address and IP in the build log. They
    are removed at the boundary rather than trusting that nobody reads it.
    """
    for key in SENSITIVE_ERROR_KEYS:
        message = re.sub(
            rf'"{key}"\s*:\s*"[^"]*"',
            f'"{key}":"<redacted>"',
            message,
        )
    return message


@dataclass(frozen=True, slots=True)
class EpiasSeries:
    """One EPIAS series and how its raw columns map to canonical names."""

    name: str
    call_key: str
    columns: Mapping[str, str]
    zero_is_missing: bool = False
    description: str = ""
    #: How many days beyond today this series may legitimately be requested
    #: for. Measured, not assumed: load-plan and mcp publish D+1, while smp
    #: rejects a future endDate outright with
    #: "(VAL)SEF1116 ... endDate must be in the past".
    publishes_future_days: int = 0
    #: Hours this series trails real time, when it is published as a rolling
    #: feed. Measured against the live API, not taken from the docs.
    publication_lag_hours: float | None = None
    #: Local wall-clock time on day D at which this series becomes available
    #: for the whole of day D+1, when it is published as a daily batch
    #: instead of a rolling feed. Exactly one of this and
    #: ``publication_lag_hours`` is set, and that choice is what decides
    #: whether a D+1 value may be a model input.
    publication_time_local: clock_time | None = None

    @property
    def value_columns(self) -> list[str]:
        return list(self.columns.values())


#: The series this project ingests. Keys are directory names under
#: ``data/raw/epias/``; ``call_key`` values are eptr2 keys, each confirmed to
#: resolve to the swagger path recorded in docs/DECISIONS.md.
SERIES: dict[str, EpiasSeries] = {
    "consumption": EpiasSeries(
        name="consumption",
        call_key="rt-cons",
        columns={"consumption": "consumption_mwh"},
        zero_is_missing=True,
        description="Realised hourly consumption, the target variable.",
        # Docs say two hours behind; measured at 1.70 h on 2026-12-03
        # 15:41 local. Kept at 2.0, which is the conservative side.
        publication_lag_hours=2.0,
    ),
    "load_plan": EpiasSeries(
        name="load_plan",
        call_key="load-plan",
        columns={"lep": "load_plan_mwh"},
        zero_is_missing=True,
        description="Official day-ahead hourly demand forecast, the benchmark."
        " Publication hour not yet measured, so it is treated as a 14:00"
        " batch like mcp until the first live run observes otherwise.",
        publishes_future_days=1,
        publication_time_local=clock_time(14, 0),
    ),
    "mcp": EpiasSeries(
        name="mcp",
        call_key="mcp",
        columns={"price": "mcp_try", "priceUsd": "mcp_usd", "priceEur": "mcp_eur"},
        description="Day-ahead market clearing price (PTF). EPIAS announces the"
        " next day's 24 hours at 14:00 local, after the 12:30 bid deadline,"
        " so a D+1 price is not known at a 10:00 issuance.",
        publishes_future_days=1,
        publication_time_local=clock_time(14, 0),
    ),
    "smp": EpiasSeries(
        name="smp",
        call_key="smp",
        columns={"systemMarginalPrice": "smp_try"},
        description="Balancing market system marginal price (SMF).",
        # Measured at 6.70 h on 2026-12-03 15:41 local; rounded up.
        publication_lag_hours=7.0,
    ),
}


@dataclass
class IngestResult:
    """What one ingestion run actually did, for logging and the quality report."""

    series: str
    start: date
    end: date
    chunks: int = 0
    rows_fetched: int = 0
    rows_kept: int = 0
    duplicate_instants: int = 0
    zeros_as_missing: int = 0
    #: Rows discarded for sitting inside the series' publication lag, where
    #: the latest hour is still being accumulated and reads low.
    provisional_dropped: int = 0
    partitions: list[Path] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "series": self.series,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "chunks": self.chunks,
            "provisional_dropped": self.provisional_dropped,
            "rows_fetched": self.rows_fetched,
            "rows_kept": self.rows_kept,
            "duplicate_instants": self.duplicate_instants,
            "zeros_as_missing": self.zeros_as_missing,
            "partitions": [str(p) for p in self.partitions],
        }


def _is_retryable(exc: BaseException) -> bool:
    """True for transient failures only."""
    message = str(exc)
    return not any(marker in message for marker in NON_RETRYABLE_MARKERS)


class EpiasClient:
    """Rate-limited, retrying wrapper around :class:`eptr2.EPTR2`.

    Credentials are passed explicitly instead of letting eptr2 read its own
    ``EPTR_USERNAME``/``EPTR_PASSWORD`` variables, so this project keeps a
    single source of truth (``EPIAS_USERNAME``/``EPIAS_PASSWORD``) that matches
    the documented ``.env`` and the GitHub secret names.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._eptr: object | None = None
        self._last_call_at = 0.0

    def _ensure_client(self) -> object:
        if self._eptr is None:
            if not self._settings.has_epias_credentials:
                raise EpiasCredentialsError(
                    "EPIAS_USERNAME and EPIAS_PASSWORD must be set; copy "
                    ".env.example to .env and fill them in."
                )
            from eptr2 import EPTR2  # imported lazily so tests need no package

            # tgt_path keeps the cached ticket out of the repository root,
            # where eptr2 would otherwise drop a credential artefact ("." is
            # its default). PATHS.cache is git-ignored.
            PATHS.cache.mkdir(parents=True, exist_ok=True)
            self._eptr = EPTR2(
                username=self._settings.epias_username.get_secret_value(),
                password=self._settings.epias_password.get_secret_value(),
                use_dotenv=False,
                recycle_tgt=True,
                tgt_path=str(PATHS.cache),
            )
        return self._eptr

    def _throttle(self) -> None:
        """Keep a minimum gap between calls, to stay a polite client."""
        gap = self._settings.epias_min_interval_s - (time.monotonic() - self._last_call_at)
        if gap > 0:
            time.sleep(gap)

    def call(self, call_key: str, **params: object) -> pd.DataFrame:
        """One EPIAS call with throttling and retries.

        HTTP 400/401/403/404 are not retried: they mean the request itself is
        wrong, so repeating it would only spend the rate budget.
        """
        client = self._ensure_client()
        for attempt in Retrying(
            stop=stop_after_attempt(self._settings.epias_max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=60),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                self._throttle()
                try:
                    raw = client.call(call_key, **params)
                except Exception as exc:
                    # `from None` matters: chaining would print the original
                    # message, which is the thing being redacted.
                    raise EpiasRequestError(sanitize_error(str(exc))) from None
                finally:
                    self._last_call_at = time.monotonic()
        return raw if isinstance(raw, pd.DataFrame) else pd.DataFrame()

    def fetch(self, call_key: str, start: date, end: date) -> pd.DataFrame:
        """One EPIAS call for an inclusive local-date range."""
        return self.call(call_key, start_date=start.isoformat(), end_date=end.isoformat())


def normalize(
    raw: pd.DataFrame,
    series: EpiasSeries,
    start: date,
    end: date,
) -> tuple[pd.DataFrame, int, int]:
    """Turn a raw EPIAS response into canonical rows.

    Returns the frame plus the number of duplicate instants dropped and the
    number of zero values reinterpreted as missing -- both are reported rather
    than silently swallowed, because they are real data-quality signals.
    """
    columns = [TS_COLUMN, *series.value_columns]
    if raw.empty or "date" not in raw.columns:
        return pd.DataFrame(columns=columns), 0, 0

    frame = pd.DataFrame({TS_COLUMN: parse_epias_timestamps(raw["date"].astype(str))})
    zeros = 0
    for raw_column, canonical in series.columns.items():
        values = pd.to_numeric(raw.get(raw_column), errors="coerce")
        if series.zero_is_missing:
            zero_mask = values == 0
            zeros += int(zero_mask.sum())
            values = values.where(~zero_mask)
        frame[canonical] = values.to_numpy()

    duplicates = int(frame[TS_COLUMN].duplicated().sum())
    frame = frame.drop_duplicates(subset=[TS_COLUMN], keep="first")

    # The API's own window is unreliable in the DST era; trust ours instead.
    lower, _ = local_day_bounds_utc(start)
    _, upper = local_day_bounds_utc(end)
    frame = frame[(frame[TS_COLUMN] >= lower) & (frame[TS_COLUMN] < upper)]

    return frame.sort_values(TS_COLUMN, ignore_index=True), duplicates, zeros


def drop_provisional(
    frame: pd.DataFrame, series: EpiasSeries, now: datetime
) -> tuple[pd.DataFrame, int]:
    """Discard hours the series has not finished publishing.

    Measured, not guessed. On 2026-12-03 the store was fetched at 14:38
    local and its last hour, 13:00 local, read 19,287 MWh against 43,372 for
    the same hour a week earlier. That hour was not a 56% collapse in
    national demand; it was still being accumulated, 1.7 hours being the
    measured lag for rt-cons. Stored as it stood it would poison the live
    score every single day and feed a false lag to the next morning's
    features.

    The rule reuses the constant the leakage gate is built from rather than
    inventing a second one, so if the lag is ever re-measured both move
    together. The discarded rows are not lost: the revision window re-fetches
    recent days on the next run, by which time they have settled.
    """
    if series.publication_lag_hours is None or frame.empty:
        return frame, 0
    cutoff = now - timedelta(hours=series.publication_lag_hours)
    keep = frame["ts_utc"] <= cutoff
    dropped = int((~keep).sum())
    if dropped:
        logger.info(
            "%s: dropped %d row(s) newer than %s, inside the %.1f h publication lag",
            series.name,
            dropped,
            cutoff.isoformat(),
            series.publication_lag_hours,
        )
    return frame.loc[keep].reset_index(drop=True), dropped


def ingest_series(
    name: str,
    start: date,
    end: date,
    *,
    client: EpiasClient | None = None,
    root: Path | None = None,
    revision_days: int = DEFAULT_REVISION_DAYS,
    settings: Settings | None = None,
) -> IngestResult:
    """Fetch only what is missing for one series and merge it into storage.

    Running this twice over the same window performs the second run's HTTP
    calls only for the revision window and leaves the stored rows unchanged.
    """
    if name not in SERIES:
        raise KeyError(f"unknown series {name!r}; known: {sorted(SERIES)}")
    series = SERIES[name]
    settings = settings or get_settings()
    root = root or (PATHS.raw / "epias")
    client = client or EpiasClient(settings)

    result = IngestResult(series=name, start=start, end=end)
    chunks = missing_ranges(
        stored_local_dates(root, name),
        start,
        end,
        chunk_days=settings.epias_chunk_days,
        revision_days=revision_days,
    )
    if not chunks:
        logger.info("%s: already complete for %s..%s", name, start, end)
        return result

    collected: list[pd.DataFrame] = []
    # Turkish local today, not the runner's: CI runs in UTC, where the
    # calendar date can differ from Turkey's for three hours a day.
    today_local = datetime.now(ISTANBUL).date()
    latest_requestable = today_local + timedelta(days=series.publishes_future_days)
    for chunk_start, chunk_end in chunks:
        # Request one extra day, because rt-cons dropped the final day on
        # DST-era ranges; normalize() trims the response back to the requested
        # days. The pad is clamped to what the series actually publishes: smp
        # rejects any future endDate.
        request_end = min(chunk_end + timedelta(days=1), latest_requestable)
        request_end = max(request_end, chunk_start)
        raw = client.fetch(series.call_key, chunk_start, request_end)
        frame, duplicates, zeros = normalize(raw, series, chunk_start, chunk_end)
        frame, provisional = drop_provisional(frame, series, datetime.now(UTC))
        result.provisional_dropped += provisional
        result.chunks += 1
        result.rows_fetched += len(raw)
        result.rows_kept += len(frame)
        result.duplicate_instants += duplicates
        result.zeros_as_missing += zeros
        if not frame.empty:
            collected.append(frame)
        logger.info(
            "%s %s..%s: %d raw rows, %d kept, %d duplicate instants, %d zeros, %d provisional",
            name,
            chunk_start,
            chunk_end,
            len(raw),
            len(frame),
            duplicates,
            zeros,
            provisional,
        )

    if collected:
        merged = pd.concat(collected, ignore_index=True)
        result.partitions = write_series(merged, root, name)
    return result
