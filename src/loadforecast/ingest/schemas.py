"""Pandera schemas: the hard contract every ingested series must satisfy.

The split between this module and :mod:`loadforecast.ingest.quality` is
deliberate. A schema failure means the data is *wrong* -- a parse error, a
unit mix-up, a duplicated key -- and should stop the pipeline. Gaps, outliers
and publication lag are expected facts of life for this data set, so they are
measured and reported by the quality module rather than raised here.

Bounds are set wide enough never to fire on legitimate Turkish values and
tight enough to catch an order-of-magnitude mistake. The province-share
corruption found during ingestion (totals about a hundred times too large) is
exactly the class of error these bounds exist for.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

#: Turkish hourly national load has run roughly 15-60 GWh over the project
#: window. These bounds sit far outside that, so they catch a unit error
#: without flagging a record peak or a holiday trough.
LOAD_MIN_MWH = 1_000.0
LOAD_MAX_MWH = 150_000.0

#: The day-ahead market floor is zero TL/MWh. The ceiling is generous because
#: the lira has inflated heavily across the window.
PRICE_MIN = 0.0
PRICE_MAX = 100_000.0


def is_utc_instant(series: pd.Series) -> bool:
    """True when the column is tz-aware and in UTC.

    Checked behaviourally rather than by dtype string: pandas 3 stores these
    as ``datetime64[us, UTC]`` while pandas 2 used nanoseconds, and pinning
    the resolution would make the schema fail on a version bump for no reason.
    """
    dtype = series.dtype
    return isinstance(dtype, pd.DatetimeTZDtype) and str(dtype.tz) == "UTC"


UTC_CHECK = Check(
    is_utc_instant,
    name="utc_tz_aware",
    error="ts_utc must be a tz-aware UTC timestamp column",
)


def _instant_column(*, unique: bool) -> Column:
    return Column(nullable=False, unique=unique, checks=[UTC_CHECK])


def _load_column() -> Column:
    # Nullable on purpose: EPIAS publishes consumption two hours behind, and
    # the normaliser rewrites bogus 0.00 MWh rows to null rather than hiding
    # them. A null here is information; a 0 would be a lie.
    return Column(
        float,
        nullable=True,
        checks=[Check.in_range(LOAD_MIN_MWH, LOAD_MAX_MWH, include_min=True, include_max=True)],
    )


def _price_column() -> Column:
    return Column(
        float,
        nullable=True,
        checks=[Check.in_range(PRICE_MIN, PRICE_MAX, include_min=True, include_max=True)],
    )


CONSUMPTION_SCHEMA = DataFrameSchema(
    {"ts_utc": _instant_column(unique=True), "consumption_mwh": _load_column()},
    strict=True,
    ordered=False,
    name="consumption",
)

LOAD_PLAN_SCHEMA = DataFrameSchema(
    {"ts_utc": _instant_column(unique=True), "load_plan_mwh": _load_column()},
    strict=True,
    ordered=False,
    name="load_plan",
)

MCP_SCHEMA = DataFrameSchema(
    {
        "ts_utc": _instant_column(unique=True),
        "mcp_try": _price_column(),
        "mcp_usd": _price_column(),
        "mcp_eur": _price_column(),
    },
    strict=True,
    ordered=False,
    name="mcp",
)

SMP_SCHEMA = DataFrameSchema(
    {"ts_utc": _instant_column(unique=True), "smp_try": _price_column()},
    strict=True,
    ordered=False,
    name="smp",
)

WEATHER_SCHEMA = DataFrameSchema(
    {
        "ts_utc": _instant_column(unique=False),
        "province": Column(str, nullable=False),
        "temperature_2m": Column(float, nullable=True, checks=[Check.in_range(-45.0, 55.0)]),
        "relative_humidity_2m": Column(float, nullable=True, checks=[Check.in_range(0.0, 100.0)]),
        "cloud_cover": Column(float, nullable=True, checks=[Check.in_range(0.0, 100.0)]),
        "shortwave_radiation": Column(float, nullable=True, checks=[Check.in_range(0.0, 1_500.0)]),
    },
    strict=True,
    ordered=False,
    # Open-Meteo returns humidity and cloud cover as integer percentages while
    # temperature and radiation are floats, so one canonical float dtype is
    # coerced rather than branching the schema per variable.
    coerce=True,
    # Long format: one row per instant *and* province.
    unique=["ts_utc", "province"],
    name="weather",
)

#: Schema for each EPIAS series name used by the ingestion layer.
EPIAS_SCHEMAS: dict[str, DataFrameSchema] = {
    "consumption": CONSUMPTION_SCHEMA,
    "load_plan": LOAD_PLAN_SCHEMA,
    "mcp": MCP_SCHEMA,
    "smp": SMP_SCHEMA,
}

#: All three weather products share one schema; they differ in provenance.
WEATHER_SCHEMAS: dict[str, DataFrameSchema] = dict.fromkeys(
    ("archive", "analysis", "forecast"), WEATHER_SCHEMA
)


def validate(frame: pd.DataFrame, schema: DataFrameSchema) -> pd.DataFrame:
    """Validate and return the frame, collecting every failure at once.

    ``lazy=True`` so a reviewer sees all violations in one report instead of
    fixing them one exception at a time.
    """
    return schema.validate(frame, lazy=True)


def schema_for(series: str) -> DataFrameSchema:
    """Schema registered for a series name, EPIAS or weather."""
    if series in EPIAS_SCHEMAS:
        return EPIAS_SCHEMAS[series]
    if series in WEATHER_SCHEMAS:
        return WEATHER_SCHEMAS[series]
    raise KeyError(f"no schema registered for {series!r}")


__all__ = [
    "EPIAS_SCHEMAS",
    "WEATHER_SCHEMAS",
    "pa",
    "schema_for",
    "validate",
]
