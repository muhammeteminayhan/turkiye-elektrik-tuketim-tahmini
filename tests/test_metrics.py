"""Tests for the scores.

Expected values are worked out by hand wherever a closed form exists, rather
than recorded from a first run. A metric test that only checks the code still
returns what it returned yesterday cannot catch a metric that was wrong on
the first day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loadforecast.models import metrics
from loadforecast.models.evaluate import (
    breakdown,
    evaluate,
    quantile_column,
    skill_against,
    with_breakdown_keys,
)

QUANTILES = (0.1, 0.5, 0.9)


class TestPointMetrics:
    def test_mae_is_the_mean_absolute_error(self) -> None:
        assert metrics.mae([10.0, 20.0], [12.0, 16.0]) == pytest.approx(3.0)

    def test_rmse_punishes_the_large_error(self) -> None:
        # Errors 0 and 10: MAE 5, RMSE sqrt(50) ~ 7.07.
        assert metrics.rmse([10.0, 20.0], [10.0, 30.0]) == pytest.approx(np.sqrt(50.0))
        assert metrics.rmse([10.0, 20.0], [10.0, 30.0]) > metrics.mae([10.0, 20.0], [10.0, 30.0])

    def test_mape_is_a_percentage(self) -> None:
        assert metrics.mape([100.0, 200.0], [110.0, 180.0]) == pytest.approx(10.0)

    def test_mape_ignores_a_near_zero_actual(self) -> None:
        # The zero row would contribute an unbounded ratio; it is excluded
        # rather than allowed to decide the score.
        result = metrics.mape([100.0, 0.0], [110.0, 50.0])
        assert result == pytest.approx(10.0)

    def test_all_zero_actuals_give_nan_not_an_exception(self) -> None:
        assert np.isnan(metrics.mape([0.0, 0.0], [1.0, 2.0]))

    def test_empty_input_gives_nan(self) -> None:
        assert np.isnan(metrics.mae([], []))
        assert np.isnan(metrics.rmse([], []))


class TestAlignment:
    def test_a_null_in_either_vector_drops_the_pair(self) -> None:
        (left, right), dropped = metrics.finite_rows([1.0, np.nan, 3.0], [1.0, 2.0, np.nan])
        assert left.tolist() == [1.0]
        assert right.tolist() == [1.0]
        assert dropped == 2

    def test_three_vectors_are_filtered_together(self) -> None:
        # The regression this guards: filtering pairwise would leave arrays
        # of different lengths whose rows no longer correspond, comparing one
        # hour's outcome against another hour's interval.
        (actual, low, high), dropped = metrics.finite_rows(
            [1.0, 2.0, 3.0], [0.0, np.nan, 2.0], [2.0, 3.0, 4.0]
        )
        assert actual.tolist() == [1.0, 3.0]
        assert low.tolist() == [0.0, 2.0]
        assert high.tolist() == [2.0, 4.0]
        assert dropped == 1

    def test_mismatched_shapes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            metrics.finite_rows([1.0, 2.0], [1.0])

    def test_no_vectors_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one vector"):
            metrics.finite_rows()


class TestPinballLoss:
    def test_the_charge_is_asymmetric(self) -> None:
        # At q=0.9 an under-forecast of 10 costs 0.9*10, an over-forecast of
        # 10 costs 0.1*10. That asymmetry is the entire point.
        assert metrics.pinball_loss([100.0], [90.0], 0.9) == pytest.approx(9.0)
        assert metrics.pinball_loss([100.0], [110.0], 0.9) == pytest.approx(1.0)

    def test_the_median_charge_is_symmetric(self) -> None:
        under = metrics.pinball_loss([100.0], [90.0], 0.5)
        over = metrics.pinball_loss([100.0], [110.0], 0.5)
        assert under == pytest.approx(over) == pytest.approx(5.0)

    @pytest.mark.parametrize("quantile", [0.1, 0.5, 0.9])
    def test_the_loss_is_minimised_at_the_true_quantile(self, quantile: float) -> None:
        # The defining property of the pinball loss, and the one thing that
        # proves this is a quantile score rather than a weighted error.
        sample = np.random.default_rng(11).normal(1000.0, 150.0, 20000)
        truth = float(np.quantile(sample, quantile))
        best = metrics.pinball_loss(sample, np.full(sample.shape, truth), quantile)
        for offset in (-60.0, -20.0, 20.0, 60.0):
            worse = metrics.pinball_loss(sample, np.full(sample.shape, truth + offset), quantile)
            assert worse > best

    def test_a_quantile_outside_the_open_interval_is_refused(self) -> None:
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError, match="strictly between"):
                metrics.pinball_loss([1.0], [1.0], bad)

    def test_mean_pinball_averages_the_quantiles(self) -> None:
        predictions = {0.1: [90.0], 0.9: [110.0]}
        expected = (
            metrics.pinball_loss([100.0], [90.0], 0.1) + metrics.pinball_loss([100.0], [110.0], 0.9)
        ) / 2
        assert metrics.mean_pinball([100.0], predictions) == pytest.approx(expected)

    def test_no_quantiles_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one quantile"):
            metrics.mean_pinball([1.0], {})


class TestIntervalMetrics:
    def test_coverage_counts_the_inclusive_interval(self) -> None:
        # Exactly on a bound counts as covered: a forecast that names the
        # outcome as its bound has not been wrong.
        assert metrics.coverage([10.0], [10.0], [20.0]) == pytest.approx(100.0)
        assert metrics.coverage([20.0], [10.0], [20.0]) == pytest.approx(100.0)
        assert metrics.coverage([21.0], [10.0], [20.0]) == pytest.approx(0.0)

    def test_coverage_drops_a_row_with_a_missing_bound(self) -> None:
        result = metrics.coverage([10.0, 50.0, 30.0], [0.0, 40.0, np.nan], [20.0, 60.0, 40.0])
        # Two usable rows, both covered.
        assert result == pytest.approx(100.0)

    def test_nominal_coverage_comes_from_the_quantiles(self) -> None:
        assert metrics.nominal_coverage(QUANTILES) == pytest.approx(80.0)
        assert metrics.nominal_coverage((0.05, 0.95)) == pytest.approx(90.0)

    def test_a_single_quantile_has_no_interval(self) -> None:
        with pytest.raises(ValueError, match="at least two quantiles"):
            metrics.nominal_coverage((0.5,))

    def test_interval_width_is_the_mean_span(self) -> None:
        assert metrics.interval_width([0.0, 10.0], [10.0, 30.0]) == pytest.approx(15.0)


class TestCrossing:
    def test_a_crossing_is_detected(self) -> None:
        # Second row has p90 below p10.
        rate = metrics.crossing_rate({0.1: [1.0, 5.0], 0.9: [2.0, 4.0]})
        assert rate == pytest.approx(50.0)

    def test_sorted_quantiles_show_no_crossing(self) -> None:
        assert metrics.crossing_rate({0.1: [1.0, 2.0], 0.9: [3.0, 4.0]}) == 0.0

    def test_one_quantile_cannot_cross(self) -> None:
        assert metrics.crossing_rate({0.5: [1.0, 2.0]}) == 0.0


class TestSkill:
    def test_halving_the_error_is_fifty_percent_skill(self) -> None:
        assert metrics.skill(5.0, 10.0) == pytest.approx(50.0)

    def test_being_worse_is_negative_skill(self) -> None:
        assert metrics.skill(20.0, 10.0) == pytest.approx(-100.0)

    def test_a_perfect_reference_gives_nan_not_infinity(self) -> None:
        assert np.isnan(metrics.skill(1.0, 0.0))

    def test_a_missing_metric_propagates_as_nan(self) -> None:
        assert np.isnan(metrics.skill(float("nan"), 10.0))


def _frame(rows: int = 240, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    actual = 35000 + 3000 * np.sin(np.arange(rows) / 24 * 2 * np.pi)
    return pd.DataFrame(
        {
            "target_mwh": actual,
            "p10": actual - 1500.0,
            "p50": actual + rng.normal(0.0, 300.0, rows),
            "p90": actual + 1500.0,
            "official": actual + rng.normal(0.0, 700.0, rows),
            "month": np.repeat([1, 7], rows // 2),
            "hour_local": np.tile(np.arange(24), rows // 24),
            "is_holiday": False,
            "is_half_day": False,
            "is_weekend": False,
            "target_date": pd.Series(
                pd.date_range("2024-01-01", periods=rows // 24).repeat(24)
            ).dt.date,
        }
    )


class TestEvaluate:
    def test_column_naming(self) -> None:
        assert quantile_column(0.1) == "p10"
        assert quantile_column(0.5) == "p50"
        assert quantile_column(0.025) == "p2.5"

    def test_sample_size_is_reported_beside_the_scores(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:5], "target_mwh"] = np.nan
        result = evaluate(frame, QUANTILES)
        assert result["dropped"] == 5
        assert result["observations"] == len(frame) - 5
        assert result["days"] == 10

    def test_a_missing_prediction_column_is_a_clear_error(self) -> None:
        frame = _frame().drop(columns=["p90"])
        with pytest.raises(KeyError, match="p90"):
            evaluate(frame, QUANTILES)

    def test_coverage_gap_is_signed_against_nominal(self) -> None:
        result = evaluate(_frame(), QUANTILES)
        # These synthetic bounds are deliberately far too wide.
        assert result["coverage_pct"] == pytest.approx(100.0)
        assert result["coverage_gap_pp"] == pytest.approx(20.0)

    def test_the_median_quantile_is_the_point_forecast(self) -> None:
        frame = _frame()
        result = evaluate(frame, QUANTILES)
        expected = metrics.mape(frame["target_mwh"], frame["p50"])
        assert result["mape_pct"] == pytest.approx(expected)

    def test_pinball_is_reported_per_quantile(self) -> None:
        result = evaluate(_frame(), QUANTILES)
        assert set(result["pinball_mwh"]) == {"0.1", "0.5", "0.9"}


class TestSkillAgainst:
    def test_a_better_model_beats_the_reference(self) -> None:
        result = skill_against(_frame(), "official", QUANTILES)
        assert result["mape_skill_pct"] > 0
        assert result["reference"] == "official"

    def test_only_rows_present_in_both_are_scored(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:30], "official"] = np.nan
        result = skill_against(frame, "official", QUANTILES)
        # EPIAS has days with no official plan; the comparison must not be
        # decided by one side simply having more data.
        assert result["observations"] == len(frame) - 30

    def test_a_missing_reference_column_is_a_clear_error(self) -> None:
        with pytest.raises(KeyError, match="nope"):
            skill_against(_frame(), "nope", QUANTILES)


class TestBreakdown:
    def test_seasons_are_derived_from_the_month(self) -> None:
        keyed = with_breakdown_keys(_frame())
        assert set(keyed["season"]) == {"kis", "yaz"}

    def test_day_kind_precedence_puts_a_holiday_above_a_weekend(self) -> None:
        frame = _frame(rows=48)
        frame["is_weekend"] = True
        frame.loc[frame.index[:24], "is_half_day"] = True
        frame.loc[frame.index[:12], "is_holiday"] = True
        kinds = with_breakdown_keys(frame)["day_kind"]
        assert kinds.iloc[0] == "tatil"
        assert kinds.iloc[12] == "yarim_gun"
        assert kinds.iloc[24] == "hafta_sonu"

    def test_breakdown_scores_each_group(self) -> None:
        table = breakdown(with_breakdown_keys(_frame()), "season", QUANTILES)
        assert list(table["season"]) == ["kis", "yaz"]
        assert table["observations"].sum() == 240

    def test_hourly_breakdown_has_a_row_per_hour(self) -> None:
        table = breakdown(_frame(), "hour_local", QUANTILES)
        assert len(table) == 24

    def test_a_missing_grouping_column_is_a_clear_error(self) -> None:
        with pytest.raises(KeyError, match="nope"):
            breakdown(_frame(), "nope", QUANTILES)


class TestNoUsableRows:
    """A window where a series is entirely absent must score NaN, not crash.

    This is not hypothetical: EPIAS has at least one day with no official
    plan, and a narrow enough breakdown group can hold nothing else.
    """

    def test_pinball_on_an_empty_overlap_is_nan(self) -> None:
        assert np.isnan(metrics.pinball_loss([np.nan, np.nan], [1.0, 2.0], 0.5))

    def test_coverage_on_an_empty_overlap_is_nan(self) -> None:
        assert np.isnan(metrics.coverage([1.0], [np.nan], [np.nan]))

    def test_interval_width_on_an_empty_overlap_is_nan(self) -> None:
        assert np.isnan(metrics.interval_width([np.nan], [np.nan]))


class TestBreakdownKeysAreOptional:
    def test_a_frame_without_calendar_columns_still_gets_a_day_kind(self) -> None:
        bare = pd.DataFrame({"target_mwh": [1.0, 2.0]})
        keyed = with_breakdown_keys(bare)
        # Nothing claims otherwise, so every row is an ordinary working day.
        assert list(keyed["day_kind"]) == ["is_gunu", "is_gunu"]
        assert "season" not in keyed.columns

    def test_only_the_flags_that_exist_are_consulted(self) -> None:
        partial = pd.DataFrame({"target_mwh": [1.0], "is_holiday": [True]})
        assert with_breakdown_keys(partial)["day_kind"].iloc[0] == "tatil"
