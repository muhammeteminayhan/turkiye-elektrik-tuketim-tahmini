"""Tests for the command that actually runs the backtest.

The reason this module exists at all is that the repository used to publish
a summary no committed code could produce. These tests pin the three things
that would quietly break that promise again: the model registry refusing a
name it does not know, the comparison being scored only on hours every model
served, and the report filename being a parameter so the deep-learning run
cannot overwrite the published one.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from loadforecast.backtest import runner
from loadforecast.config import Settings
from loadforecast.reporting import backtest as reporting


def _frame(models: tuple[str, ...], days: int = 3, serve: dict[str, int] | None = None):
    """Predictions for several models, optionally with one serving fewer days.

    ``serve`` names how many days a model answered; the rest of its rows
    carry NaN quantiles, which is how a model that declines an issuance for
    want of history appears in the stored parquet.
    """
    rows = []
    first = dt.date(2025, 1, 1)
    for name in models:
        answered = (serve or {}).get(name, days)
        for offset in range(days):
            issue = first + dt.timedelta(days=offset)
            hours = pd.date_range(
                pd.Timestamp(issue + dt.timedelta(days=1), tz="UTC"), periods=24, freq="h"
            )
            actual = np.full(24, 35000.0) + np.arange(24) * 100
            served = offset < answered
            rows.append(
                pd.DataFrame(
                    {
                        "ts_utc": hours,
                        "issue_date": issue,
                        "target_date": issue + dt.timedelta(days=1),
                        "hour_local": hours.tz_convert("Europe/Istanbul").hour,
                        "target_mwh": actual,
                        "p10": actual - 1000 if served else np.nan,
                        "p50": actual if served else np.nan,
                        "p90": actual + 1000 if served else np.nan,
                        "official_mwh": actual + 200,
                        runner.reporting.MODEL_COLUMN: name,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


class TestModelBuilders:
    def test_an_unknown_name_is_refused_with_the_known_ones(self) -> None:
        """A typo in a model name must not silently produce a shorter table."""
        with pytest.raises(KeyError, match="lightgbm_quantil"):
            runner.model_builders(["lightgbm_quantil"], Settings(), pd.DataFrame())

    def test_the_default_set_resolves_without_the_deep_learning_extra(self) -> None:
        """CI installs no torch, so resolving the daily set must not import it."""
        builders = runner.model_builders(runner.DEFAULT_MODELS, Settings(), pd.DataFrame())
        assert set(builders) == set(runner.DEFAULT_MODELS)
        assert all(callable(build) for build in builders.values())

    def test_nhits_is_not_in_the_default_set(self) -> None:
        """Pinned because the daily workflow's runtime depends on it."""
        assert "nhits_quantile" not in runner.DEFAULT_MODELS
        assert "nhits_quantile" in runner.COMPARISON_MODELS


class TestSharedHours:
    def test_only_the_hours_every_model_served_survive(self) -> None:
        models = ("lightgbm_quantile", "nhits_quantile")
        frame = _frame(models, days=3, serve={"nhits_quantile": 2})
        shared = runner.shared_hours(frame, models)
        assert shared["issue_date"].nunique() == 2
        assert len(shared) == 2 * 24 * len(models)

    def test_each_model_keeps_the_same_hour_count(self) -> None:
        """The point of the restriction: neither model is scored on more rows."""
        models = ("lightgbm_quantile", "nhits_quantile")
        shared = runner.shared_hours(_frame(models, serve={"nhits_quantile": 1}), models)
        counts = shared.groupby("model").size()
        assert counts.nunique() == 1

    def test_a_model_that_served_nothing_empties_the_comparison(self) -> None:
        """Better an empty table than one model's scores labelled a comparison."""
        models = ("lightgbm_quantile", "nhits_quantile")
        shared = runner.shared_hours(_frame(models, serve={"nhits_quantile": 0}), models)
        assert shared.empty


class TestReportFilename:
    def test_the_comparison_does_not_overwrite_the_published_summary(self, tmp_path) -> None:
        reporting.write_report({"a": 1}, root=tmp_path)
        reporting.write_report({"b": 2}, root=tmp_path, filename="headtohead_summary.json")
        published = json.loads((tmp_path / reporting.REPORT_FILENAME).read_text())
        assert published == {"a": 1}
        assert (tmp_path / "headtohead_summary.json").exists()


class TestPriceSeries:
    def test_an_unstored_price_series_yields_nothing_rather_than_raising(self, tmp_path) -> None:
        """The backtest's own scores do not need prices; only the cost does.

        Raising here would make a missing optional series fail a whole run,
        and returning a half-joined frame would make the cost wrong. Nothing
        is the honest third option -- and the caller logs it.
        """
        assert runner._price_series(raw_root=tmp_path) == (None, None)
