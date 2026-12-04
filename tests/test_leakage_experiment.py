"""Tests for the weather-leakage comparison.

``run_experiment`` runs three full backtests, so it is not unit-tested here;
its parts are. The arithmetic that turns three sets of scores into a claim
about what a leak is worth is the piece that must not be wrong, because that
claim is the headline of the report.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from loadforecast.backtest.leakage_experiment import (
    HONEST_VARIANT,
    VARIANTS,
    VariantResult,
    _summarise,
    common_issue_dates,
    variant_inputs,
)
from loadforecast.config import get_settings
from loadforecast.features.build import FeatureInputs
from loadforecast.ingest.storage import write_series


class TestVariantTable:
    def test_the_honest_variant_is_the_only_leak_free_one(self) -> None:
        leaky = {name for name, (_, is_leaky) in VARIANTS.items() if is_leaky}
        assert leaky == {"archive", "analysis"}
        assert VARIANTS[HONEST_VARIANT][1] is False

    def test_an_unknown_variant_is_refused(self) -> None:
        base = FeatureInputs(
            consumption=pd.Series(dtype="float64"),
            forecast_temperature=pd.Series(dtype="float64"),
            archive_temperature=pd.Series(dtype="float64"),
            calendar=pd.DataFrame(),
        )
        with pytest.raises(KeyError, match="unknown variant"):
            variant_inputs("era5", base)


class TestVariantInputs:
    def _base(self, index: pd.DatetimeIndex) -> FeatureInputs:
        return FeatureInputs(
            consumption=pd.Series(30000.0, index=index),
            forecast_temperature=pd.Series(10.0, index=index),
            archive_temperature=pd.Series(20.0, index=index),
            calendar=pd.DataFrame(),
        )

    def test_the_honest_variant_is_returned_unchanged(self) -> None:
        index = pd.date_range("2024-06-01", periods=24, freq="h", tz="UTC")
        base = self._base(index)
        assert variant_inputs(HONEST_VARIANT, base) is base

    def test_a_leaky_variant_swaps_only_the_target_day_source(self, tmp_path) -> None:
        index = pd.date_range("2024-06-01", periods=24, freq="h", tz="UTC")
        base = self._base(index)
        weights = pd.Series([0.6, 0.4], index=["Istanbul", "Ankara"], name="weight")
        rows = [
            {"ts_utc": stamp, "province": name, "temperature_2m": 35.0}
            for stamp in index
            for name in weights.index
        ]
        write_series(
            pd.DataFrame(rows),
            tmp_path / "weather",
            "archive",
            key_columns=("ts_utc", "province"),
        )
        swapped = variant_inputs("archive", base, weights=weights, data_root=tmp_path)
        # The target-day slot now carries actuals...
        assert swapped.forecast_temperature.iloc[0] == pytest.approx(35.0)
        # ...while the lagged weather is untouched, so the experiment varies
        # one thing rather than two.
        assert swapped.archive_temperature.equals(base.archive_temperature)
        assert swapped.consumption.equals(base.consumption)

    def test_an_empty_store_is_a_clear_error(self, tmp_path) -> None:
        index = pd.date_range("2024-06-01", periods=4, freq="h", tz="UTC")
        with pytest.raises(ValueError, match="no stored weather"):
            variant_inputs("archive", self._base(index), data_root=tmp_path)


class TestCommonIssueDates:
    def test_only_days_every_variant_built_are_kept(self) -> None:
        days = [dt.date(2024, 1, n) for n in (1, 2, 3)]
        matrices = {
            "archive": pd.DataFrame({"issue_date": days}),
            "analysis": pd.DataFrame({"issue_date": days}),
            "forecast": pd.DataFrame({"issue_date": days[:2]}),
        }
        # The forecast product's outage must shorten every variant, or the
        # leaky ones are handed extra days of winter.
        assert common_issue_dates(matrices) == days[:2]

    def test_no_overlap_gives_an_empty_list(self) -> None:
        matrices = {
            "a": pd.DataFrame({"issue_date": [dt.date(2024, 1, 1)]}),
            "b": pd.DataFrame({"issue_date": [dt.date(2024, 2, 1)]}),
        }
        assert common_issue_dates(matrices) == []

    def test_no_matrices_gives_an_empty_list(self) -> None:
        assert common_issue_dates({}) == []


class TestSummarise:
    def _results(self, honest_mape: float, archive_mape: float) -> list[VariantResult]:
        return [
            VariantResult("archive", "archive", True, {"mape_pct": archive_mape}),
            VariantResult("analysis", "analysis", True, {"mape_pct": honest_mape}),
            VariantResult(HONEST_VARIANT, "forecast", False, {"mape_pct": honest_mape}),
        ]

    def test_the_advantage_is_signed_towards_the_leak(self) -> None:
        summary = _summarise(
            self._results(3.0, 2.0),
            [dt.date(2024, 1, 1), dt.date(2024, 1, 2)],
            {"archive": 0, "analysis": 0, "forecast": 22},
            (0.1, 0.5, 0.9),
            get_settings(),
        )
        rows = {row["variant"]: row for row in summary["variants"]}
        # Archive scores 2.0 against the honest 3.0, so the leak is worth a
        # full percentage point, a third of the honest error.
        assert rows["archive"]["mape_advantage_pp"] == pytest.approx(1.0)
        assert rows["archive"]["mape_advantage_pct_of_honest"] == pytest.approx(100 / 3)
        assert rows[HONEST_VARIANT]["mape_advantage_pp"] == pytest.approx(0.0)

    def test_the_window_and_the_skips_are_reported(self) -> None:
        summary = _summarise(
            self._results(3.0, 2.0),
            [dt.date(2024, 1, 1), dt.date(2024, 1, 5)],
            {"archive": 0, "analysis": 0, "forecast": 22},
            (0.1, 0.5, 0.9),
            get_settings(),
        )
        assert summary["window"]["issuance_days_shared"] == 2
        assert summary["window"]["first_issue_date"] == "2024-01-01"
        assert summary["build_skips_by_variant"]["forecast"] == 22
        assert "enforces when" in summary["note"]

    def test_a_zero_honest_error_does_not_divide_by_zero(self) -> None:
        summary = _summarise(
            self._results(0.0, 0.0),
            [dt.date(2024, 1, 1)],
            {},
            (0.5,),
            get_settings(),
        )
        rows = {row["variant"]: row for row in summary["variants"]}
        assert rows["archive"]["mape_advantage_pct_of_honest"] is None

    def test_every_variant_keeps_its_leak_label(self) -> None:
        summary = _summarise(
            self._results(3.0, 2.0),
            [dt.date(2024, 1, 1)],
            {},
            (0.5,),
            get_settings(),
        )
        labels = {row["variant"]: row["leaky"] for row in summary["variants"]}
        assert labels == {"archive": True, "analysis": True, "forecast": False}


class TestReportWriter:
    """The writer is tested without running the experiment behind it.

    A real run fits the model 141 times. What can break here is the file
    handling and the stamping, so that is what is exercised; the experiment
    itself is covered by the tests above.
    """

    def test_the_report_lands_where_the_readme_looks(self, tmp_path, monkeypatch) -> None:
        from loadforecast.reporting import leakage

        monkeypatch.setattr(
            leakage, "run_experiment", lambda **kwargs: {"variants": [], "note": "stub"}
        )
        path = leakage.run(root=tmp_path)
        assert path.name == leakage.REPORT_FILENAME
        assert path.parent == tmp_path

    def test_the_stamp_does_not_overwrite_the_result(self, tmp_path, monkeypatch) -> None:
        import json

        from loadforecast.reporting import leakage

        monkeypatch.setattr(
            leakage, "run_experiment", lambda **kwargs: {"variants": ["a"], "note": "stub"}
        )
        written = json.loads(leakage.run(root=tmp_path).read_text(encoding="utf-8"))
        assert written["variants"] == ["a"]
        assert written["note"] == "stub"
        assert "generated_at" in written

    def test_turkish_text_survives_the_round_trip(self, tmp_path, monkeypatch) -> None:
        """The reports carry Turkish, so ensure_ascii=False has to hold.

        The dotless i below is the point of the test, not an accident, which
        is why the confusable-character rule is silenced on these two lines.
        """
        import json

        from loadforecast.reporting import leakage

        note = "sızıntı ölçümü"  # noqa: RUF001
        monkeypatch.setattr(leakage, "run_experiment", lambda **kwargs: {"note": note})
        written = json.loads(leakage.run(root=tmp_path).read_text(encoding="utf-8"))
        assert written["note"] == note
        raw = (tmp_path / leakage.REPORT_FILENAME).read_text(encoding="utf-8")
        assert note in raw, "ensure_ascii=False must keep the letters themselves"
