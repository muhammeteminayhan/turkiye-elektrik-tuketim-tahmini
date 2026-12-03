"""Structural breaks: periods where the load-weather relationship itself moved.

A holiday is a recurring calendar fact the model can learn. A structural
break is not: it is a stretch of history during which demand stopped
following its usual rules, and feeding it to a model as ordinary data teaches
the model something that will never happen again.

Two breaks matter for Turkish electricity demand in this project's window:

**The pandemic.** Closures and curfews cut industrial and commercial load
while raising residential load, and shifted the hour-of-day shape as well as
its level. The effect is large, prolonged, and not repeating.

**The 6 February 2023 earthquakes.** Eleven southeastern provinces lost
demand outright through destruction and displacement, including Gaziantep and
Adana, which carry weather weight in this model. Unlike the pandemic this
break is partly permanent, so it is a level shift and not only an episode.

Honesty about boundaries is the point of the ``evidence`` field. Some dates
are documented facts; others are where this project chose to draw a line
because demand has to be split somewhere. Mixing the two silently would make
a modelling judgement look like a citation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

#: The date is stated by the cited source.
SOURCED = "sourced"
#: The date is this project's modelling boundary, not a documented event.
#: Restrictions were lifted piecemeal over months with no single end date, so
#: a regime window has to end somewhere; it is written down rather than
#: hidden, and the backtest is deliberately insensitive to it (training
#: starts well after).
MODELLING_CHOICE = "modelling_choice"

PANDEMIC = "pandemic"
EARTHQUAKE = "earthquake"

_WIKI_COVID = "https://en.wikipedia.org/wiki/Timeline_of_the_COVID-19_pandemic_in_Turkey"
_WIKI_QUAKE = "https://en.wikipedia.org/wiki/2023_Turkey%E2%80%93Syria_earthquakes"
_LOCKDOWN_2021 = "https://www.posta.com.tr/son-dakika/turkiye-tam-kapanmaya-geciyor-iste-tam-kapanma-tarihleri-2323935"


@dataclass(frozen=True, slots=True)
class Break:
    """One period during which demand did not follow its usual rules."""

    name: str
    kind: str
    start: date
    end: date | None
    start_evidence: str
    end_evidence: str
    source_url: str
    description: str

    def covers(self, day: date) -> bool:
        if day < self.start:
            return False
        return self.end is None or day <= self.end

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "start": self.start.isoformat(),
            "end": self.end.isoformat() if self.end else None,
            "start_evidence": self.start_evidence,
            "end_evidence": self.end_evidence,
            "source_url": self.source_url,
            "description": self.description,
        }


BREAKS: tuple[Break, ...] = (
    Break(
        name="covid_regime",
        kind=PANDEMIC,
        start=date(2020, 3, 16),
        end=date(2021, 6, 30),
        start_evidence=SOURCED,
        end_evidence=MODELLING_CHOICE,
        source_url=_WIKI_COVID,
        description=(
            "Broad pandemic regime. Start is the school and university closure "
            "of 16 March 2020, the first measure wide enough to move national "
            "load. End is a modelling boundary, not an event: restrictions "
            "were withdrawn gradually through 2021."
        ),
    ),
    Break(
        name="covid_full_lockdown",
        kind=PANDEMIC,
        start=date(2021, 4, 29),
        end=date(2021, 5, 17),
        start_evidence=SOURCED,
        end_evidence=SOURCED,
        source_url=_LOCKDOWN_2021,
        description=(
            "The one nationwide full lockdown, 29 April 19:00 to 17 May 05:00 "
            "local time. The most extreme demand episode in the record, and it "
            "swallowed Ramazan Bayrami 2021, so the holiday effect for those "
            "days is not measurable separately."
        ),
    ),
    Break(
        name="earthquake_2023",
        kind=EARTHQUAKE,
        start=date(2023, 2, 6),
        end=None,
        start_evidence=SOURCED,
        end_evidence=MODELLING_CHOICE,
        source_url=_WIKI_QUAKE,
        description=(
            "Mw 7.8 at 04:17:35 and Mw 7.5 at 13:24:49 local time on 6 "
            "February 2023. Left open-ended on purpose: the demand loss in the "
            "affected provinces is partly permanent, so this is a level shift "
            "rather than an episode with an end date."
        ),
    ),
)

#: Days of the acute earthquake aftermath, when the drop is steepest and the
#: hour-of-day shape is distorted by outages rather than by behaviour.
EARTHQUAKE_ACUTE_DAYS = 14


def breaks_for(day: date, kinds: tuple[str, ...] | None = None) -> tuple[Break, ...]:
    """Every break covering ``day``, optionally filtered by kind."""
    return tuple(
        item for item in BREAKS if item.covers(day) and (kinds is None or item.kind in kinds)
    )


def break_flags(day: date) -> dict[str, bool | int]:
    """Flags a model can consume for one local day.

    ``earthquake_acute`` separates the first fortnight, when supply was
    interrupted, from the lasting level shift that follows: the two are
    different phenomena and a single flag would blur them.
    """
    quake = next(item for item in BREAKS if item.name == "earthquake_2023")
    acute = 0 <= (day - quake.start).days < EARTHQUAKE_ACUTE_DAYS
    return {
        "is_pandemic": any(item.kind == PANDEMIC for item in breaks_for(day)),
        "is_full_lockdown": any(item.name == "covid_full_lockdown" for item in breaks_for(day)),
        "is_post_earthquake": quake.covers(day),
        "earthquake_acute": acute,
    }
