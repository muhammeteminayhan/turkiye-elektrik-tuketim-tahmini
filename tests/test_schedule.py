"""The daily job must start after its own information cutoff.

This is a timing invariant, not a style preference, and it broke silently
once. The cutoff gate admits every value publishable by the configured
issuance time; a job started *before* that instant asks for data that has
not arrived, and gets a quietly staler frontier than the backtest trained
on. The first published schedule ran at 09:17 Istanbul against a 10:00
cutoff and lost the newest admissible consumption hour -- small in MWh,
but it meant the published forecast could not be reproduced by rerunning
its own command.

The cron is read out of the workflow with a regex rather than a YAML
parser: the assertion is about one scalar, and the project owes itself no
new dependency for it.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, time
from pathlib import Path

import pytest

from loadforecast.config import get_settings
from loadforecast.features.cutoff import ISTANBUL

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
DAILY = WORKFLOWS / "daily-forecast.yml"
WEEKLY = WORKFLOWS / "weekly-retrain.yml"

#: Every workflow that calls ``build-features``. The builder writes a row
#: for the newest stored consumption day -- today -- against a cutoff of
#: 10:00, so any job that runs it inherits the same timing constraint,
#: whatever else it does afterwards.
MATRIX_BUILDERS = (DAILY, WEEKLY)

#: Gate closure for day-ahead bids, recorded with its source in
#: docs/DECISIONS.md. A forecast computed after this is still honest but no
#: longer usable by the participant it is written for, so the schedule is
#: bounded on both sides.
BID_DEADLINE_LOCAL = time(12, 30)

# The day-of-week field is captured but not asserted on: daily and weekly
# jobs differ there and the invariant under test is the time of day.
CRON = re.compile(
    r'^\s*-\s*cron:\s*"(?P<minute>\d{1,2})\s+(?P<hour>\d{1,2})\s+\*\s+\*\s+(?P<dow>\*|\d)"\s*$',
    re.M,
)


def parse_cron(text: str) -> time:
    """The one schedule in a workflow, as an Istanbul wall clock.

    Raises rather than returning a default: a schedule this test cannot read
    is a schedule it cannot vouch for, and quietly passing would be worse
    than failing.
    """
    matches = CRON.findall(text)
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one cron, found {matches}")
    minute, hour, _dow = matches[0]
    minute, hour = int(minute), int(hour)
    # Built in UTC and converted, because cron fires in UTC while the cutoff
    # is a Turkish wall clock. Doing that subtraction by hand is how an hour
    # goes missing.
    fired = datetime(2026, 1, 1, hour, minute, tzinfo=UTC)
    return fired.astimezone(ISTANBUL).time()


def scheduled_start_local(workflow: Path = DAILY) -> time:
    return parse_cron(workflow.read_text(encoding="utf-8"))


class TestEveryMatrixBuilderStartsAfterTheCutoff:
    @pytest.mark.parametrize("workflow", MATRIX_BUILDERS, ids=lambda p: p.stem)
    def test_the_cron_is_later_than_the_issuance_instant(self, workflow: Path) -> None:
        """Later, not merely equal.

        Arriving at 10:00 sharp is not enough: the newest admissible
        consumption hour is itself published two hours behind real time, so a
        job starting on the cutoff races the feed it depends on.
        """
        issuance = get_settings().issuance_time_local
        start = scheduled_start_local(workflow)
        assert start > issuance, (
            f"{workflow.name} starts at {start} Istanbul but the cutoff gate "
            f"admits data published up to {issuance}; it would ask for hours "
            "that have not been published yet"
        )


class TestTheDailyJobIsBoundedOnBothSides:
    def test_it_still_beats_the_bid_deadline(self) -> None:
        """A forecast computed after the gate closes is a useless one."""
        assert scheduled_start_local(DAILY) < BID_DEADLINE_LOCAL

    def test_the_weekly_job_follows_the_daily_one(self) -> None:
        """So the two do not race each other for the same ingest.

        The weekly refit has no deadline to meet and reads the data store the
        daily job has just saved; starting it first would mean two jobs
        fetching the same days and writing the same cache key.
        """
        assert scheduled_start_local(WEEKLY) > scheduled_start_local(DAILY)


class TestTheScheduleIsActuallyRead:
    def test_the_workflow_exists_where_the_test_looks(self) -> None:
        assert DAILY.is_file()
        assert WEEKLY.is_file()

    def test_utc_is_converted_rather_than_assumed(self) -> None:
        """07:47 UTC is 10:47 in Istanbul, which is permanently UTC+03:00."""
        assert parse_cron('    - cron: "47 7 * * *"') == time(10, 47)

    def test_the_schedule_that_broke_is_rejected(self) -> None:
        """The 09:17 start this test exists to prevent."""
        before_cutoff = parse_cron('    - cron: "17 6 * * *"')
        assert before_cutoff < get_settings().issuance_time_local

    @pytest.mark.parametrize(
        "text",
        [
            "",
            'on:\n  schedule:\n    - cron: "*/5 * * * *"\n',
            '    - cron: "47 7 * * *"\n    - cron: "17 6 * * *"\n',
        ],
        ids=["nothing", "not-daily", "two-of-them"],
    )
    def test_a_schedule_it_cannot_read_fails_loudly(self, text: str) -> None:
        with pytest.raises(AssertionError, match="exactly one cron"):
            parse_cron(text)
