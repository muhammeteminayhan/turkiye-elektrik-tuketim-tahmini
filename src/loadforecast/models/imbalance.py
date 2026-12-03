"""A money figure for forecast error, so the metric means something.

A MAPE improvement from 2.9% to 2.6% is not an argument anyone outside the
team can weigh. The same error expressed as the imbalance cost it would have
incurred is.

**This is a deliberate simplification and must be labelled as one wherever it
is quoted.** The cost here is

    sum over hours of  |error in MWh| x |PTF - SMF|

where PTF is the day-ahead market clearing price and SMF the system marginal
price. It captures the thing that actually drives the bill -- being on the
wrong side of the gap between the two prices -- and omits the rest of the
Turkish settlement rules:

* **Direction is ignored.** Real settlement is asymmetric: a short position
  is charged at the higher of the two prices and a long position credited at
  the lower, so being short in a tight hour costs more than being long by the
  same amount. Taking the absolute value averages those two cases.
* **The statutory coefficients are omitted** (the 0.97 and 1.03 applied to
  the credited and charged legs).
* **No KUPST**, no imbalance grouping, no portfolio netting across a balancing
  group, and no settlement-period aggregation.

So the number is an order-of-magnitude comparison between forecasts on
identical hours, not an invoice. It is still worth computing, because the
price spread is strongly hour-dependent: the same MWh of error is nearly free
in an hour when the two prices agree and expensive when they diverge, and a
model tuned on MAPE alone is indifferent to that.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from loadforecast.features.build import TARGET_COLUMN
from loadforecast.models import metrics

MCP_COLUMN = "mcp_try_mwh"
SMP_COLUMN = "smp_try_mwh"
SPREAD_COLUMN = "price_spread_try_mwh"

#: Named so the simplification travels with the number in every report.
COST_BASIS = (
    "simplified: sum |error MWh| x |PTF - SMF|; direction, the statutory "
    "0.97/1.03 coefficients, KUPST and portfolio netting are all omitted"
)


def attach_prices(frame: pd.DataFrame, mcp: pd.Series, smp: pd.Series) -> pd.DataFrame:
    """Join the two prices for the scored hours and derive their spread.

    Both are settlement outcomes published after the issuance, so they are
    joined here rather than in the feature builders: they price the error, and
    nothing in the model may see them.
    """
    result = frame.copy()
    index = pd.DatetimeIndex(frame["ts_utc"])
    result[MCP_COLUMN] = mcp.reindex(index).to_numpy()
    result[SMP_COLUMN] = smp.reindex(index).to_numpy()
    result[SPREAD_COLUMN] = (result[MCP_COLUMN] - result[SMP_COLUMN]).abs()
    return result


def imbalance_cost(
    frame: pd.DataFrame,
    prediction_column: str,
    target: str = TARGET_COLUMN,
) -> dict[str, object]:
    """The simplified imbalance cost of one forecast over the scored hours.

    Rows missing a price, an outcome or a prediction are dropped and counted,
    like every other score in this project: a cost computed over a quietly
    smaller set of hours is not comparable to one computed over all of them.
    """
    if prediction_column not in frame.columns:
        raise KeyError(f"frame is missing the prediction column {prediction_column!r}")
    for required in (SPREAD_COLUMN, target):
        if required not in frame.columns:
            raise KeyError(f"frame is missing {required!r}; call attach_prices first")

    (actual, predicted, spread), dropped = metrics.finite_rows(
        frame[target], frame[prediction_column], frame[SPREAD_COLUMN]
    )
    if not actual.size:
        return {
            "basis": COST_BASIS,
            "hours": 0,
            "dropped": dropped,
            "total_cost_try": float("nan"),
            "cost_per_hour_try": float("nan"),
            "cost_per_mwh_error_try": float("nan"),
            "mean_spread_try_mwh": float("nan"),
        }

    error = np.abs(actual - predicted)
    cost = error * spread
    total_error = float(error.sum())
    return {
        "basis": COST_BASIS,
        "hours": int(actual.size),
        "dropped": dropped,
        "total_cost_try": float(cost.sum()),
        "cost_per_hour_try": float(cost.mean()),
        # The marginal figure: what one more MWh of error cost on average.
        # Differs from mean spread whenever error and spread move together,
        # which is the asymmetry a MAPE-only view cannot see.
        "cost_per_mwh_error_try": (
            float(cost.sum() / total_error) if total_error else float("nan")
        ),
        "mean_spread_try_mwh": float(spread.mean()),
    }


def compare_costs(
    frame: pd.DataFrame,
    prediction_columns: Sequence[str],
    target: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Costs for several forecasts, scored on the hours all of them cover.

    The common-hours restriction is the point. Comparing a cost computed over
    every hour against one computed over the subset a rival forecast happens
    to cover would decide the comparison by coverage rather than by accuracy.
    """
    missing = [name for name in prediction_columns if name not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing prediction column(s): {missing}")
    common = frame.dropna(subset=[*prediction_columns, target, SPREAD_COLUMN])
    rows = [
        {"forecast": name, **imbalance_cost(common, name, target)} for name in prediction_columns
    ]
    table = pd.DataFrame(rows)
    cheapest = table["total_cost_try"].min()
    table["excess_over_best_try"] = table["total_cost_try"] - cheapest
    table["excess_over_best_pct"] = (
        (table["total_cost_try"] / cheapest - 1.0) * 100.0 if cheapest else np.nan
    )
    return table
