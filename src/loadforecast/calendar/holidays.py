"""Turkish holiday calendar, assembled from a library plus verified additions.

Three kinds of non-working day move Turkish electricity demand, and they come
from three different places:

**Fixed and religious holidays** come from the ``holidays`` package. Its Turkey
entity was checked rather than assumed: it ships a ``half_day`` category that
already covers the afternoon eves (``"... (saat 13.00'ten)"``) for Ramazan
Bayramı, Kurban Bayramı and Cumhuriyet Bayramı, and its religious dates shift
correctly across 2016-2027. So the eves do not have to be hand-built, which is
the usual trap here.

**Administrative leave and bridge days** (*idari izin*, *köprü günü*) are
declared by presidential circular in the Resmî Gazete and appear in no
library. They live in ``data/reference/holidays_tr.csv`` with a source URL per
row, and a row without a verifiable source is not added at all -- an invented
day off would corrupt exactly the days this model is judged on.

**Weekends** are ordinary and handled by the feature layer, not here.

Everything is keyed on the *local* calendar day, because "a holiday" is a
statement about Turkish wall-clock time, never about a UTC instant.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import holidays as holidays_pkg
import pandas as pd

from loadforecast.config import PATHS
from loadforecast.timeutils import iter_dates

logger = logging.getLogger(__name__)

CALENDAR_FILENAME = "holidays_tr.csv"

#: Both categories the Turkey entity supports. ``half_day`` is what carries
#: the afternoon eves, and leaving it out is why many Turkish load models
#: mis-handle bayram eves.
CATEGORIES = ("public", "half_day")

#: Marker the library appends to a half-day name, in its default language.
HALF_DAY_MARKER = "saat 13.00"

#: Hour at which a half day stops being a working day, local time.
HALF_DAY_FROM_HOUR = 13

#: Row types used by the reference CSV.
TYPE_OFFICIAL = "resmi"
TYPE_RELIGIOUS = "dini"
TYPE_EVE_HALF = "arife_yarim"
TYPE_ADMIN_LEAVE = "idari_izin"
TYPE_BRIDGE = "kopru"

RELIGIOUS_NAMES = ("Ramazan Bayramı", "Kurban Bayramı")

#: Days of fasting before Ramazan Bayramı. The lunar month is 29 or 30 days,
#: so deriving the window from the Bayram can be a day out at the start.
RAMADAN_LENGTH_DAYS = 30


@dataclass(frozen=True, slots=True)
class Holiday:
    """One calendar entry, as stored in the reference CSV."""

    date: date
    name: str
    type: str
    is_half_day: bool
    source_url: str


def _classify(name: str, *, is_half_day: bool) -> str:
    if is_half_day:
        return TYPE_EVE_HALF
    if any(religious in name for religious in RELIGIOUS_NAMES):
        return TYPE_RELIGIOUS
    return TYPE_OFFICIAL


def library_holidays(years: Iterable[int]) -> list[Holiday]:
    """Fixed and religious holidays, including half-day eves, from the library."""
    years = sorted(set(years))
    entries = holidays_pkg.country_holidays("TR", years=years, categories=CATEGORIES, language="tr")
    version = getattr(holidays_pkg, "__version__", "unknown")
    source = f"python-holidays {version} (TR, categories={'+'.join(CATEGORIES)})"
    out = []
    for day, name in sorted(entries.items()):
        is_half = HALF_DAY_MARKER in name
        out.append(
            Holiday(
                date=day,
                name=name,
                type=_classify(name, is_half_day=is_half),
                is_half_day=is_half,
                source_url=source,
            )
        )
    return out


def ramadan_windows(years: Iterable[int]) -> tuple[tuple[date, date], ...]:
    """The fasting month for each year, derived from Ramazan Bayramı.

    Measured, not guessed at: grouping eleven years of consumption by weekday
    showed working days through Ramadan running below their neighbours with a
    visibly flatter midday ramp, in every year where the month fell clear of
    other effects -- a real demand signal distinct from the Bayram holiday
    that follows it.

    The first day of Ramazan Bayramı is 1 Shawwal, so the month before it is
    Ramadan. Deriving the window this way avoids adding a Hijri-calendar
    dependency for one feature; the cost is up to a day of error at the start,
    which is why the flag is a month marker and not a day index.
    """
    windows = []
    for year in sorted(set(years)):
        entries = holidays_pkg.country_holidays("TR", years=[year], language="tr")
        eids = sorted(day for day, name in entries.items() if "Ramazan Bayramı" in name)
        if not eids:
            continue
        first_eid = eids[0]
        windows.append(
            (first_eid - timedelta(days=RAMADAN_LENGTH_DAYS), first_eid - timedelta(days=1))
        )
    return tuple(windows)


def calendar_path(root: Path | None = None) -> Path:
    return (root or PATHS.reference) / CALENDAR_FILENAME


def build_calendar(
    years: Iterable[int],
    extra: Iterable[Holiday] = (),
) -> pd.DataFrame:
    """Merge library holidays with verified administrative additions.

    An ``extra`` row for a day the library already covers wins, so a circular
    that upgrades an eve to a full day off is representable.
    """
    rows = {entry.date: entry for entry in library_holidays(years)}
    for entry in extra:
        if not entry.source_url:
            raise ValueError(
                f"{entry.date} ({entry.name}) has no source_url; an unverified "
                "day off must not enter the calendar"
            )
        rows[entry.date] = entry

    frame = pd.DataFrame(
        [
            {
                "date": entry.date.isoformat(),
                "name": entry.name,
                "type": entry.type,
                "is_half_day": entry.is_half_day,
                "source_url": entry.source_url,
            }
            for entry in sorted(rows.values(), key=lambda item: item.date)
        ]
    )
    return frame


def write_calendar(frame: pd.DataFrame, root: Path | None = None) -> Path:
    target = calendar_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


@lru_cache(maxsize=4)
def load_calendar(root: Path | None = None) -> pd.DataFrame:
    """The committed calendar, with ``date`` parsed to ``datetime.date``."""
    target = calendar_path(root)
    if not target.exists():
        raise FileNotFoundError(
            f"{target} is missing; run `loadforecast build-calendar` to create it"
        )
    frame = pd.read_csv(target)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame["is_half_day"] = frame["is_half_day"].astype(bool)
    return frame


def holiday_blocks(frame: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive full days off into blocks.

    A four-day bayram behaves nothing like four unrelated days off, so the
    feature layer needs the block it belongs to and its position inside it.
    Half days are excluded: they are working days until the afternoon.
    """
    full_days = sorted(frame.loc[~frame["is_half_day"], "date"])
    rows = []
    block_id = 0
    for index, day in enumerate(full_days):
        if index == 0 or day != full_days[index - 1] + timedelta(days=1):
            block_id += 1
            position = 1
        else:
            position += 1
        rows.append({"date": day, "block_id": block_id, "position_in_block": position})
    blocks = pd.DataFrame(rows, columns=["date", "block_id", "position_in_block"])
    if blocks.empty:
        return blocks.assign(block_length=pd.Series(dtype="int64"))
    lengths = blocks.groupby("block_id")["position_in_block"].transform("max")
    return blocks.assign(block_length=lengths)


def daily_calendar_features(
    start: date,
    end: date,
    frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per local day with the holiday features the models consume.

    Columns: ``date``, ``is_holiday``, ``is_half_day``, ``holiday_type``,
    ``block_length``, ``position_in_block``, ``days_to_holiday``,
    ``days_from_holiday``, ``is_ramadan``.

    Distance-to-holiday is signed and bounded by the window, so a day far from
    any holiday gets a large value rather than a null the model has to guess
    the meaning of.
    """
    frame = load_calendar() if frame is None else frame
    blocks = holiday_blocks(frame).set_index("date")
    by_date = frame.set_index("date")

    days = list(iter_dates(start, end))
    full_holidays = sorted(frame.loc[~frame["is_half_day"], "date"])
    horizon = (end - start).days + 1
    ramadan = ramadan_windows(range(start.year, end.year + 1))

    records = []
    for day in days:
        entry = by_date.loc[day] if day in by_date.index else None
        block = blocks.loc[day] if day in blocks.index else None
        future = [h for h in full_holidays if h >= day]
        past = [h for h in full_holidays if h <= day]
        records.append(
            {
                "date": day,
                "is_holiday": entry is not None and not bool(entry["is_half_day"]),
                "is_half_day": entry is not None and bool(entry["is_half_day"]),
                "holiday_type": str(entry["type"]) if entry is not None else "",
                "block_length": int(block["block_length"]) if block is not None else 0,
                "position_in_block": int(block["position_in_block"]) if block is not None else 0,
                "days_to_holiday": (future[0] - day).days if future else horizon,
                "days_from_holiday": (day - past[-1]).days if past else horizon,
                "is_ramadan": any(lo <= day <= hi for lo, hi in ramadan),
            }
        )
    return pd.DataFrame(records)


def half_day_hours(day: date, frame: pd.DataFrame | None = None) -> tuple[int, int] | None:
    """Local hour range that is *not* a working period on a half day.

    Returns ``(13, 23)`` for an afternoon eve, or ``None`` when the day is not
    a half day. The afternoon, not the whole day, is what shows the drop.
    """
    frame = load_calendar() if frame is None else frame
    match = frame.loc[frame["date"] == day]
    if match.empty or not bool(match.iloc[0]["is_half_day"]):
        return None
    return (HALF_DAY_FROM_HOUR, 23)
