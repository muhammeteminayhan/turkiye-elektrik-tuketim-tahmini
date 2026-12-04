"""Tests for the backtest report file.

Every model figure in the README is read out of this JSON, so what matters
here is that the file says what the measurement said: the per-year and
per-hour breakdowns are present, numpy scalars survive json.dumps, and the
imbalance cost never appears without the note saying it is simplified.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from loadforecast.reporting import backtest as report


def _predictions(days: int = 40, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    first = dt.date(2024, 1, 1)
    for offset in range(days):
        issue = first + dt.timedelta(days=offset)
        hours = pd.date_range(
            pd.Timestamp(issue + dt.timedelta(days=1), tz="UTC"), periods=24, freq="h"
        )
        local = hours.tz_convert("Europe/Istanbul")
        actual = 35000 + 4000 * np.sin(2 * np.pi * local.hour / 24) + rng.normal(0, 400, 24)
        frames.append(
            pd.DataFrame(
                {
                    "ts_utc": hours,
                    "issue_date": issue,
                    "target_date": issue + dt.timedelta(days=1),
                    "hour_local": local.hour,
                    "month": local.month,
                    "is_holiday": False,
                    "is_half_day": False,
                    "is_weekend": local.day_of_week >= 5,
                    "target_mwh": actual,
                    "p10": actual - 1400,
                    "p50": actual + rng.normal(0, 250, 24),
                    "p90": actual + 1400,
                    "official_mwh": actual + rng.normal(0, 700, 24),
                    "staleness_days": offset % 30,
                    report.MODEL_COLUMN: "lightgbm_quantile",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestPrepare:
    def test_the_year_key_is_added_for_the_breakdown(self) -> None:
        """A correction measured on one window is applied to others.

        How well it travels across years is a property the report has to
        expose rather than average away, so the key must be there.
        """
        frame = report.prepare(_predictions())
        assert "issue_year" in frame.columns
        assert set(frame["issue_year"]) == {2024}

    def test_staleness_is_bucketed_with_its_labels(self) -> None:
        frame = report.prepare(_predictions())
        assert set(frame["staleness_bucket"].dropna()) <= set(report.STALENESS_LABELS)

    def test_a_frame_without_staleness_still_prepares(self) -> None:
        raw = _predictions().drop(columns=["staleness_days"])
        frame = report.prepare(raw)
        assert "staleness_bucket" not in frame.columns


class TestMeasure:
    def test_every_breakdown_key_present_in_the_data_is_reported(self) -> None:
        measured = report.measure(_predictions())
        tables = measured["models"]["lightgbm_quantile"]["breakdowns"]
        for key in ("hour_local", "day_kind", "season", "staleness_bucket", "issue_year"):
            assert key in tables, key
            assert tables[key], f"{key} table is empty"

    def test_the_window_records_how_the_run_was_configured(self) -> None:
        measured = report.measure(_predictions())
        window = measured["window"]
        assert window["issuance_days"] == 40
        for key in ("quantiles", "retrain_every_days", "issuance_time_local"):
            assert key in window

    def test_the_official_note_states_the_handicap(self) -> None:
        """The comparison is not symmetric, and the file has to say so."""
        note = report.measure(_predictions())["official_benchmark"]["note"]
        assert "10:00" in note and "14:00" in note

    def test_the_whole_report_survives_json(self) -> None:
        """numpy scalars are the usual cause of an unserialisable report."""
        measured = report.measure(_predictions())
        text = json.dumps(measured)
        assert json.loads(text)["window"]["issuance_days"] == 40

    def test_no_cost_section_without_prices(self) -> None:
        measured = report.measure(_predictions())
        assert not measured.get("imbalance_cost")

    def test_the_cost_never_appears_without_its_basis(self) -> None:
        frame = _predictions()
        stamps = pd.DatetimeIndex(frame["ts_utc"].unique())
        mcp = pd.Series(2000.0, index=stamps)
        smp = pd.Series(2600.0, index=stamps)
        measured = report.measure(frame, mcp=mcp, smp=smp)
        cost = measured["imbalance_cost"]
        assert cost, "prices were supplied, so the section must exist"
        # Every row carries its own basis: a cost figure must never travel
        # without the sentence saying what it leaves out.
        assert all("simplified" in row["basis"] for row in cost)


class TestWrite:
    def test_it_lands_where_the_readme_looks(self, tmp_path) -> None:
        path = report.write_report({"ok": True}, root=tmp_path)
        assert path.name == report.REPORT_FILENAME
        assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}


class TestJsonable:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (np.int64(3), 3),
            (np.float64(1.5), 1.5),
            (np.bool_(True), True),
            (float("nan"), None),
            (float("inf"), None),
        ],
    )
    def test_scalars_become_plain_python(self, value, expected) -> None:
        assert report._jsonable(value) == expected

    def test_a_date_becomes_its_iso_form(self) -> None:
        assert report._jsonable(dt.date(2024, 5, 1)) == "2024-05-01"

    def test_nesting_is_followed(self) -> None:
        nested = {"a": [np.int64(1), {"b": np.float64(2.0)}]}
        assert report._jsonable(nested) == {"a": [1, {"b": 2.0}]}
