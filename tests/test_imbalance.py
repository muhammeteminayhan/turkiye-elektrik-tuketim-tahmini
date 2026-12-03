"""Tests for the simplified imbalance cost.

Expected values are computed by hand from the definition, because the whole
value of this metric is that the arithmetic is simple enough to check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loadforecast.features.build import TARGET_COLUMN
from loadforecast.models.imbalance import (
    COST_BASIS,
    MCP_COLUMN,
    SMP_COLUMN,
    SPREAD_COLUMN,
    attach_prices,
    compare_costs,
    imbalance_cost,
)

HOURS = pd.date_range("2024-03-01", periods=4, freq="h", tz="UTC")


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_utc": HOURS,
            TARGET_COLUMN: [1000.0, 1000.0, 1000.0, 1000.0],
            "p50": [900.0, 1100.0, 1000.0, 950.0],
            "rival": [1000.0, 1000.0, 1000.0, 1000.0],
        }
    )


def _prices() -> tuple[pd.Series, pd.Series]:
    mcp = pd.Series([2000.0, 2000.0, 2000.0, 2000.0], index=HOURS)
    smp = pd.Series([2000.0, 2100.0, 1800.0, 2050.0], index=HOURS)
    return mcp, smp


class TestAttachPrices:
    def test_the_spread_is_the_absolute_difference(self) -> None:
        mcp, smp = _prices()
        result = attach_prices(_frame(), mcp, smp)
        assert result[SPREAD_COLUMN].tolist() == [0.0, 100.0, 200.0, 50.0]
        assert result[MCP_COLUMN].notna().all()
        assert result[SMP_COLUMN].notna().all()

    def test_an_hour_with_no_price_becomes_null(self) -> None:
        mcp, smp = _prices()
        result = attach_prices(_frame(), mcp.iloc[:2], smp)
        assert result[MCP_COLUMN].isna().sum() == 2


class TestImbalanceCost:
    def test_the_total_matches_the_definition(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        result = imbalance_cost(priced, "p50")
        # Errors 100, 100, 0, 50 against spreads 0, 100, 200, 50:
        # 0 + 10000 + 0 + 2500 = 12500.
        assert result["total_cost_try"] == pytest.approx(12500.0)
        assert result["hours"] == 4
        assert result["cost_per_hour_try"] == pytest.approx(3125.0)

    def test_a_perfect_forecast_costs_nothing(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        result = imbalance_cost(priced, "rival")
        assert result["total_cost_try"] == pytest.approx(0.0)
        assert np.isnan(result["cost_per_mwh_error_try"])

    def test_error_in_a_zero_spread_hour_is_free(self) -> None:
        # The asymmetry a MAPE-only view cannot see: the first hour has a
        # 100 MWh error and contributes nothing.
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        single = priced.iloc[[0]]
        assert imbalance_cost(single, "p50")["total_cost_try"] == pytest.approx(0.0)

    def test_cost_per_mwh_of_error_is_error_weighted(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        result = imbalance_cost(priced, "p50")
        # 12500 TRY over 250 MWh of total error.
        assert result["cost_per_mwh_error_try"] == pytest.approx(50.0)
        # It differs from the mean spread (87.5) because error and spread do
        # not line up, which is exactly what this figure is for.
        assert result["mean_spread_try_mwh"] == pytest.approx(87.5)

    def test_rows_without_a_price_are_dropped_and_counted(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp.iloc[:2], smp)
        result = imbalance_cost(priced, "p50")
        assert result["hours"] == 2
        assert result["dropped"] == 2

    def test_no_usable_hours_gives_nan_not_a_crash(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        priced[SPREAD_COLUMN] = np.nan
        result = imbalance_cost(priced, "p50")
        assert result["hours"] == 0
        assert np.isnan(result["total_cost_try"])

    def test_the_basis_travels_with_the_number(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        result = imbalance_cost(priced, "p50")
        # The simplification must be impossible to quote without.
        assert result["basis"] == COST_BASIS
        assert "simplified" in result["basis"]

    def test_a_missing_prediction_column_is_a_clear_error(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        with pytest.raises(KeyError, match="nope"):
            imbalance_cost(priced, "nope")

    def test_unpriced_frames_say_what_to_call_first(self) -> None:
        with pytest.raises(KeyError, match="attach_prices"):
            imbalance_cost(_frame(), "p50")


class TestCompareCosts:
    def test_forecasts_are_ranked_against_the_cheapest(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        table = compare_costs(priced, ["p50", "rival"])
        best = table.loc[table["forecast"] == "rival"].iloc[0]
        worst = table.loc[table["forecast"] == "p50"].iloc[0]
        assert best["excess_over_best_try"] == pytest.approx(0.0)
        assert worst["excess_over_best_try"] == pytest.approx(12500.0)

    def test_only_hours_all_forecasts_cover_are_scored(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        priced.loc[priced.index[:2], "rival"] = np.nan
        table = compare_costs(priced, ["p50", "rival"])
        # Otherwise the comparison is decided by coverage, not accuracy.
        assert set(table["hours"]) == {2}

    def test_a_missing_column_is_a_clear_error(self) -> None:
        mcp, smp = _prices()
        priced = attach_prices(_frame(), mcp, smp)
        with pytest.raises(KeyError, match="nope"):
            compare_costs(priced, ["p50", "nope"])
