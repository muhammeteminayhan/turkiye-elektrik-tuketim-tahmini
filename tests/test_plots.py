"""Tests for the README figures.

Figures are checked for being produced from the right data and for degrading
honestly when the data is missing, not for how they look. The one property
worth asserting about content is that the reliability curve reports the
coverage the metrics module computes - a figure that drew a flattering curve
while the JSON said otherwise would be worse than no figure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loadforecast.reporting import plots


def _predictions(days: int = 21, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-05-01", periods=days * 24, freq="h", tz="UTC")
    local = hours.tz_convert("Europe/Istanbul")
    actual = 35000 + 4000 * np.sin(2 * np.pi * local.hour / 24) + rng.normal(0, 600, len(hours))
    frame = pd.DataFrame(
        {
            "ts_utc": hours,
            "target_date": local.date,
            "hour_local": local.hour,
            "month": local.month,
            "is_holiday": False,
            "is_half_day": False,
            "is_weekend": local.day_of_week >= 5,
            "target_mwh": actual,
            "p10": actual - 1500,
            "p50": actual + rng.normal(0, 300, len(hours)),
            "p90": actual + 1500,
            "official_mwh": actual + rng.normal(0, 800, len(hours)),
            "model": plots.PRIMARY_MODEL,
        }
    )
    # A second model must be filtered out by every figure.
    other = frame.copy()
    other["model"] = "seasonal_naive"
    other["p50"] = actual + rng.normal(0, 3000, len(hours))
    return pd.concat([frame, other], ignore_index=True)


QUANTILES = (0.1, 0.5, 0.9)


@pytest.fixture
def predictions() -> pd.DataFrame:
    return _predictions()


class TestFiguresAreWritten:
    def test_every_figure_lands_in_the_given_folder(
        self, predictions: pd.DataFrame, tmp_path
    ) -> None:
        written = plots.draw_all(predictions, QUANTILES, root=tmp_path)
        assert len(written) == 5
        for path in written:
            assert path.parent == tmp_path
            assert path.stat().st_size > 0

    def test_the_folder_is_created_if_absent(self, predictions: pd.DataFrame, tmp_path) -> None:
        target = tmp_path / "nested" / "img"
        assert plots.reliability(predictions, QUANTILES, root=target).exists()


class TestReliabilityMatchesTheMetrics:
    def test_the_curve_reports_what_the_metrics_module_computes(
        self, predictions: pd.DataFrame, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A figure that flattered the model would be worse than no figure.

        The observed values are read back out of the labels the figure
        annotates, and compared against the same computation the JSON report
        uses.
        """
        seen: list[str] = []
        real_annotate = plots.plt.Axes.annotate

        def spy(axis, text, *args, **kwargs):
            seen.append(str(text))
            return real_annotate(axis, text, *args, **kwargs)

        monkeypatch.setattr(plots.plt.Axes, "annotate", spy)
        plots.reliability(predictions, QUANTILES, root=tmp_path)

        frame = predictions.loc[predictions["model"] == plots.PRIMARY_MODEL]
        expected = []
        for quantile in QUANTILES:
            (left, right), _ = plots.metrics.finite_rows(
                frame["target_mwh"], frame[f"p{quantile * 100:g}"]
            )
            expected.append(f"{float((left <= right).mean() * 100.0):.1f}%")
        assert seen == expected


class TestOnlyThePrimaryModelIsDrawn:
    def test_the_benchmark_rows_are_excluded(self, predictions: pd.DataFrame, tmp_path) -> None:
        only_primary = predictions.loc[predictions["model"] == plots.PRIMARY_MODEL]
        both = plots.error_by_hour(predictions, root=tmp_path)
        single = plots.error_by_hour(only_primary, root=tmp_path / "single")
        # Identical inputs after filtering must give identical bytes, which
        # proves the benchmark's much larger error never reached the figure.
        assert both.read_bytes() == single.read_bytes()


class TestHonestDegradation:
    def test_a_missing_official_column_skips_only_that_figure(
        self, predictions: pd.DataFrame, tmp_path
    ) -> None:
        without = predictions.drop(columns=["official_mwh"])
        written = plots.draw_all(without, QUANTILES, root=tmp_path)
        names = {path.name for path in written}
        assert "aylik_hata.png" not in names
        assert "kalibrasyon.png" in names

    def test_the_monthly_figure_says_what_it_needs(
        self, predictions: pd.DataFrame, tmp_path
    ) -> None:
        without = predictions.drop(columns=["official_mwh"])
        with pytest.raises(KeyError, match="official plan"):
            plots.monthly_skill(without, root=tmp_path)

    def test_a_single_day_still_draws_the_sample_week(self, tmp_path) -> None:
        one_day = _predictions(days=1)
        assert plots.sample_week(one_day, root=tmp_path).exists()


class TestTitlesMatchTheData:
    """A caption is a claim, and a claim gets checked like any other."""

    def test_the_hourly_title_names_the_measured_worst_hour(self, tmp_path, monkeypatch) -> None:
        # Hour 14 is given a much larger error than any other, so a title
        # derived from the table must name it. The first version of this
        # figure asserted "the morning ramp is hardest" in a hardcoded
        # string, above a curve that peaked in the afternoon.
        import matplotlib.pyplot as plt

        frame = _predictions()
        worst = 14
        spoiled = frame["hour_local"] == worst
        frame.loc[spoiled, "p50"] = frame.loc[spoiled, "target_mwh"] * 1.5

        captured: list[str] = []
        original = plt.Axes.set_title

        def record(self, label, *args, **kwargs):
            captured.append(str(label))
            return original(self, label, *args, **kwargs)

        monkeypatch.setattr(plt.Axes, "set_title", record)
        path = plots.error_by_hour(frame, root=tmp_path)

        assert path.exists()
        assert captured and f"{worst:02d}:00" in captured[0]

    def test_a_partial_month_is_left_off_the_monthly_figure(self, tmp_path) -> None:
        """Two days of a month must not be drawn beside thirty-day months.

        The real window ends mid-month and has a 22-day hole in January
        2024. Plotted as ordinary points, those two months showed sharp
        spikes that read as the model falling apart.
        """
        import matplotlib.pyplot as plt

        frame = _predictions(days=70)
        # Keep the first month whole and leave two days of the next.
        months = pd.to_datetime(frame["target_date"]).dt.to_period("M")
        first = months.min()
        keep = (months == first) | (
            (months == first + 1) & (pd.to_datetime(frame["target_date"]).dt.day <= 2)
        )
        frame = frame.loc[keep]

        drawn: list[int] = []
        original = plt.Axes.plot

        def record(self, *args, **kwargs):
            if args:
                drawn.append(len(args[0]))
            return original(self, *args, **kwargs)

        plt.Axes.plot = record
        try:
            plots.monthly_skill(frame, root=tmp_path)
        finally:
            plt.Axes.plot = original
        assert drawn and max(drawn) == 1, "only the full month may be plotted"
