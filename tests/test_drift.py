"""Tests for the live-versus-backtest drift check.

The behaviour worth pinning is the refusals: it must not judge on too few
days, and it must not quietly pass when a report it needs is missing. An
alert system that fires on four days of data, or stays green because it
could not find the file, is worse than no alert system.
"""

from __future__ import annotations

import json

import pytest

from loadforecast.config import get_settings
from loadforecast.live import drift


def _backtest(mape: float = 2.4) -> dict[str, object]:
    return {"models": {drift.PRIMARY_MODEL: {"scores": {"mape_pct": mape}}}}


def _live(mape: float, days: int) -> dict[str, object]:
    return {
        "scores": {"mape_pct": mape},
        "window": {"issuance_days_scored": days},
    }


class TestRefusals:
    def test_a_missing_report_is_not_a_pass(self) -> None:
        assert drift.compare(None, _backtest())["status"] == drift.STATUS_MISSING
        assert drift.compare(_live(2.4, 30), None)["status"] == drift.STATUS_MISSING

    def test_a_report_without_a_mape_is_not_a_pass(self) -> None:
        verdict = drift.compare({"scores": {}, "window": {}}, _backtest())
        assert verdict["status"] == drift.STATUS_MISSING

    def test_too_few_days_is_refused_rather_than_judged(self) -> None:
        settings = get_settings()
        short = settings.drift_min_scored_days - 1
        # Deliberately a terrible live score: it must still not fire.
        verdict = drift.compare(_live(99.0, short), _backtest(), settings=settings)
        assert verdict["status"] == drift.STATUS_INSUFFICIENT
        assert str(short) in verdict["detail"]

    def test_the_verdict_always_shows_its_working(self) -> None:
        verdict = drift.compare(_live(2.5, 30), _backtest(2.4))
        for key in ("backtest_mape_pct", "live_mape_pct", "live_days_scored", "tolerance_pct"):
            assert key in verdict


class TestVerdict:
    def test_a_live_score_matching_the_backtest_is_ok(self) -> None:
        verdict = drift.compare(_live(2.4, 30), _backtest(2.4))
        assert verdict["status"] == drift.STATUS_OK
        assert verdict["excess_pct"] == pytest.approx(0.0)

    def test_a_better_live_score_is_ok(self) -> None:
        verdict = drift.compare(_live(2.0, 30), _backtest(2.4))
        assert verdict["status"] == drift.STATUS_OK
        assert verdict["excess_pct"] < 0

    def test_slipping_past_the_tolerance_degrades(self) -> None:
        settings = get_settings().model_copy(update={"drift_mape_tolerance_pct": 25.0})
        verdict = drift.compare(_live(2.75, 30), _backtest(2.0), settings=settings)
        assert verdict["status"] == drift.STATUS_DEGRADED
        assert verdict["excess_pct"] == pytest.approx(37.5)

    def test_sitting_on_the_tolerance_does_not_degrade(self) -> None:
        """The boundary is a decision, so it is pinned.

        Exactly at the tolerance is acceptable; only past it is not. The
        numbers are halves and quarters so the arithmetic is exact in binary
        -- 2.4 against a 25% tolerance lands on 25.000000000000004 and would
        make this test a coin toss rather than a statement about the rule.
        """
        settings = get_settings().model_copy(update={"drift_mape_tolerance_pct": 25.0})
        verdict = drift.compare(_live(2.5, 30), _backtest(2.0), settings=settings)
        assert verdict["excess_pct"] == 25.0
        assert verdict["status"] == drift.STATUS_OK


class TestFiles:
    def test_it_reads_the_reports_folder_and_writes_a_verdict(self, tmp_path) -> None:
        (tmp_path / drift.BACKTEST_FILENAME).write_text(
            json.dumps(_backtest(2.4)), encoding="utf-8"
        )
        (tmp_path / drift.LIVE_FILENAME).write_text(json.dumps(_live(2.45, 30)), encoding="utf-8")
        verdict = drift.run(root=tmp_path)
        assert verdict["status"] == drift.STATUS_OK
        written = json.loads((tmp_path / drift.REPORT_FILENAME).read_text(encoding="utf-8"))
        assert written == verdict

    def test_an_empty_reports_folder_says_missing(self, tmp_path) -> None:
        assert drift.measure(root=tmp_path)["status"] == drift.STATUS_MISSING
