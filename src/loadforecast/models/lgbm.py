"""LightGBM quantile regression: one booster per quantile.

Quantile regression is used rather than a point model with an assumed error
distribution, because the error of a day-ahead load forecast is neither
constant nor symmetric: it widens at the morning ramp and on the days around
a bayram, and a normal interval fitted to the average would be too narrow
exactly where the cost of being wrong is highest.

One booster per quantile is the price of that. The boosters do not know about
each other, so nothing forces P90 above P10 and crossings do occur; they are
sorted by :func:`loadforecast.models.base.sort_quantiles` and the rate is
measured rather than assumed to be zero.

**Categorical levels are frozen at fit time.** The calendar can present a
holiday type the training window never contained -- an administrative leave
day, say. Re-deriving the category codes at predict time would silently remap
every level, so the fitted levels are stored and reapplied, and an unseen
level becomes missing, which the boosters handle natively. This is a train
and serve skew that would never show up in a backtest built with one call.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import lightgbm as lgb
import pandas as pd

from loadforecast.config import Settings, get_settings
from loadforecast.features.build import TARGET_COLUMN, feature_columns
from loadforecast.models.base import sort_quantiles
from loadforecast.models.evaluate import quantile_column

logger = logging.getLogger(__name__)

#: Columns that describe the evaluation rather than the hour, added by
#: ``with_breakdown_keys`` after prediction. Never fed to a model: ``season``
#: and ``day_kind`` are derived from columns the model already has.
NON_FEATURE_COLUMNS: frozenset[str] = frozenset({"season", "day_kind", "official_mwh"})


def model_features(matrix: pd.DataFrame) -> list[str]:
    """The feature columns a booster is trained on."""
    return [name for name in feature_columns(matrix) if name not in NON_FEATURE_COLUMNS]


class LightGBMQuantile:
    """A gradient-boosted quantile forecaster over the gated feature matrix."""

    name = "lightgbm_quantile"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._boosters: dict[float, lgb.Booster] = {}
        self._features: list[str] = []
        self._categories: dict[str, pd.Index] = {}
        self._best_rounds: dict[float, int] = {}
        self._shifts: dict[float, float] = {}

    # -- dtype handling ---------------------------------------------------- #

    def _freeze_categories(self, frame: pd.DataFrame) -> None:
        self._categories = {}
        for name in self._features:
            column = frame[name]
            if column.dtype == "object" or isinstance(column.dtype, pd.CategoricalDtype):
                self._categories[name] = pd.Index(pd.Categorical(column).categories)

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Cast to the dtypes LightGBM accepts, using the fitted levels."""
        prepared = pd.DataFrame(index=frame.index)
        for name in self._features:
            column = frame[name]
            if name in self._categories:
                prepared[name] = pd.Categorical(column, categories=self._categories[name])
            elif column.dtype == "bool":
                prepared[name] = column.astype("int8")
            else:
                prepared[name] = pd.to_numeric(column, errors="coerce")
        return prepared

    # -- the contract ------------------------------------------------------ #

    def _params(self, quantile: float) -> dict[str, object]:
        settings = self.settings
        return {
            "objective": "quantile",
            "alpha": quantile,
            "metric": "quantile",
            "num_leaves": settings.lgbm_num_leaves,
            "learning_rate": settings.lgbm_learning_rate,
            "min_data_in_leaf": settings.lgbm_min_data_in_leaf,
            "feature_fraction": settings.lgbm_feature_fraction,
            "bagging_fraction": settings.lgbm_bagging_fraction,
            "bagging_freq": settings.lgbm_bagging_freq,
            "seed": settings.random_seed,
            "deterministic": True,
            "verbosity": -1,
            "num_threads": 0,
        }

    def _split(self, labelled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Fitting rows, an early-stopping tail and a calibration tail.

        All three are cut in time order and the two tails are disjoint. A
        random split would scatter hours of the same day across the parts,
        letting the model validate against its own neighbours -- the same leak
        as a lag that is too short, and it shows up the same way: an interval
        that looks fine in training and covers far too little out of sample.

        Reusing one tail for both jobs would calibrate on rows already spent
        choosing the number of boosting rounds, which is how a calibration
        step ends up certifying the overfitting it was meant to correct.
        """
        settings = self.settings
        issue_dates = sorted(labelled["issue_date"].unique())
        needed = settings.lgbm_validation_days + settings.lgbm_calibration_days
        if needed == 0 or len(issue_dates) <= needed:
            if needed:
                logger.warning(
                    "training window has %d issuance days, fewer than the %d "
                    "needed for a validation and calibration tail; fitting on "
                    "all of them without early stopping or recalibration",
                    len(issue_dates),
                    needed,
                )
            empty = labelled.iloc[0:0]
            return labelled, empty, empty

        calibration_start = issue_dates[-settings.lgbm_calibration_days]
        validation_start = issue_dates[-needed]
        return (
            labelled.loc[labelled["issue_date"] < validation_start],
            labelled.loc[
                (labelled["issue_date"] >= validation_start)
                & (labelled["issue_date"] < calibration_start)
            ],
            labelled.loc[labelled["issue_date"] >= calibration_start],
        )

    def _raw_predict(self, features: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        """Booster output, before recalibration and before sorting."""
        design = self._prepare(features)
        return pd.DataFrame(
            {
                quantile_column(quantile): self._boosters[quantile].predict(design)
                for quantile in sorted(quantiles)
            },
            index=features.index,
        )

    def _calibrate(self, calibration: pd.DataFrame, quantiles: Sequence[float]) -> None:
        """Shift each quantile by the empirical quantile of its own residuals.

        The same device the seasonal-naive benchmark uses to build its
        interval, applied to booster output instead of to a lag. For quantile
        ``q`` we want ``P(y <= p_q) = q``; the ``q``-quantile of ``y - p_q``
        over held-out rows is the offset that makes that hold on those rows,
        so it is added. The median shift corrects point bias at the same time,
        which is why it is not special-cased.
        """
        self._shifts = {}
        if calibration.empty:
            return
        raw = self._raw_predict(calibration, quantiles)
        actual = calibration[TARGET_COLUMN].to_numpy(dtype="float64")
        for quantile in sorted(quantiles):
            residual = pd.Series(actual - raw[quantile_column(quantile)].to_numpy()).dropna()
            self._shifts[quantile] = (
                float(residual.quantile(quantile)) if not residual.empty else 0.0
            )

    def fit(self, train: pd.DataFrame, quantiles: Sequence[float]) -> None:
        labelled = train.loc[train[TARGET_COLUMN].notna()]
        if labelled.empty:
            raise ValueError("no labelled rows to train on")
        self._features = model_features(labelled)
        self._freeze_categories(labelled)
        fitting, validation, calibration = self._split(labelled)

        design = self._prepare(fitting)
        target = fitting[TARGET_COLUMN].to_numpy(dtype="float64")
        categorical = sorted(self._categories)
        has_validation = not validation.empty
        if has_validation:
            valid_design = self._prepare(validation)
            valid_target = validation[TARGET_COLUMN].to_numpy(dtype="float64")

        self._boosters = {}
        self._best_rounds = {}
        for quantile in sorted(quantiles):
            dataset = lgb.Dataset(
                design, label=target, categorical_feature=categorical, free_raw_data=False
            )
            valid_sets = []
            callbacks = []
            if has_validation:
                valid_sets = [
                    lgb.Dataset(
                        valid_design,
                        label=valid_target,
                        categorical_feature=categorical,
                        reference=dataset,
                        free_raw_data=False,
                    )
                ]
                callbacks = [
                    lgb.early_stopping(self.settings.lgbm_early_stopping_rounds, verbose=False)
                ]
            booster = lgb.train(
                self._params(quantile),
                dataset,
                num_boost_round=self.settings.lgbm_num_boost_round,
                valid_sets=valid_sets,
                callbacks=callbacks,
            )
            self._boosters[quantile] = booster
            self._best_rounds[quantile] = int(booster.best_iteration or booster.num_trees())
        self._calibrate(calibration, quantiles)
        logger.info(
            "fitted %d boosters on %d rows (%d validation, %d calibration) and "
            "%d features; rounds used %s of %d; quantile shifts %s",
            len(self._boosters),
            len(fitting),
            len(validation),
            len(calibration),
            len(self._features),
            self._best_rounds,
            self.settings.lgbm_num_boost_round,
            {q: round(v, 1) for q, v in sorted(self._shifts.items())},
        )

    def predict(self, features: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        if not self._boosters:
            raise ValueError("the model must be fitted before it predicts")
        unknown = sorted(set(quantiles) - set(self._boosters))
        if unknown:
            raise KeyError(f"no booster was fitted for quantile(s): {unknown}")
        result = self._raw_predict(features, quantiles)
        for quantile in sorted(quantiles):
            result[quantile_column(quantile)] += self._shifts.get(quantile, 0.0)
        return sort_quantiles(result, quantiles)

    def importance(self) -> pd.DataFrame:
        """Gain-based importance per feature, averaged over the quantiles."""
        if not self._boosters:
            raise ValueError("the model must be fitted before reporting importance")
        frames = [
            pd.Series(
                booster.feature_importance("gain"),
                index=booster.feature_name(),
                name=str(quantile),
            )
            for quantile, booster in sorted(self._boosters.items())
        ]
        table = pd.concat(frames, axis=1)
        table["mean_gain"] = table.mean(axis=1)
        return table.sort_values("mean_gain", ascending=False)
