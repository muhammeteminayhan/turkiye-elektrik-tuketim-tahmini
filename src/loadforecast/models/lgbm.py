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
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from loadforecast.config import Settings, get_settings
from loadforecast.features.build import TARGET_COLUMN, feature_columns
from loadforecast.models.base import sort_quantiles
from loadforecast.models.benchmarks import OFFICIAL_COLUMN
from loadforecast.models.evaluate import quantile_column

logger = logging.getLogger(__name__)

#: Columns that describe the evaluation rather than the hour, added by
#: ``with_breakdown_keys`` after prediction. Never fed to a model: ``season``
#: and ``day_kind`` are derived from columns the model already has.
NON_FEATURE_COLUMNS: frozenset[str] = frozenset({"season", "day_kind", OFFICIAL_COLUMN})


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
        self._offsets: dict[tuple[object, float], float] = {}
        self._pooled_offsets: dict[float, float] = {}
        self._oof: pd.DataFrame = pd.DataFrame()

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

    def _out_of_fold_residuals(
        self, fitting: pd.DataFrame, quantiles: Sequence[float]
    ) -> pd.DataFrame:
        """Predictions for blocks of the fit window, made without seeing them.

        An expanding time-ordered split: block ``i`` is predicted by a model
        trained on blocks before it. The residuals are therefore genuinely out
        of sample over the whole training window, rather than drawn from the
        strip next to the rows the boosters were early-stopped on.
        """
        blocks = self.settings.lgbm_calibration_folds
        issue_dates = sorted(fitting["issue_date"].unique())
        if blocks < 2:
            return pd.DataFrame()
        if not self._features:
            raise ValueError("cross-fitting needs the feature list from a fit")
        # Each block must be thick enough that its shadow model resembles the
        # model being calibrated. Blocks of a few days would produce
        # residuals describing a different, much weaker model.
        if len(issue_dates) // blocks < self.settings.lgbm_calibration_min_block_days:
            logger.warning(
                "%d issuance days split %d ways gives blocks of %d days, under "
                "the %d-day minimum; calibrating on the adjacent tail instead",
                len(issue_dates),
                blocks,
                len(issue_dates) // blocks,
                self.settings.lgbm_calibration_min_block_days,
            )
            return pd.DataFrame()

        size = len(issue_dates) // blocks
        collected: list[pd.DataFrame] = []
        for index in range(1, blocks):
            boundary = issue_dates[index * size]
            earlier = fitting.loc[fitting["issue_date"] < boundary]
            held = fitting.loc[
                (fitting["issue_date"] >= boundary)
                & (
                    fitting["issue_date"]
                    < (
                        issue_dates[(index + 1) * size]
                        if index + 1 < blocks
                        else issue_dates[-1] + timedelta(days=1)
                    )
                )
            ]
            if earlier.empty or held.empty:
                continue
            # A shadow model that saw a small share of the window is not the
            # model being calibrated, and with an expanding window it is also
            # trained on the oldest regime. Its residuals inflate the band on
            # both counts, so they are left out rather than pooled in.
            seen = len(earlier["issue_date"].unique()) / len(issue_dates)
            if seen < self.settings.lgbm_calibration_min_shadow_fraction:
                logger.debug(
                    "skipping block %d: its shadow saw %.0f%% of the window",
                    index,
                    seen * 100,
                )
                continue
            shadow = LightGBMQuantile(self.settings)
            shadow._features = self._features
            shadow._categories = self._categories
            shadow._boosters = shadow._train_boosters(earlier, quantiles, rounds=self._best_rounds)
            predicted = shadow._raw_predict(held, quantiles)
            predicted[TARGET_COLUMN] = held[TARGET_COLUMN].to_numpy()
            # Carry the grouping column through, or the two calibration
            # settings would cancel each other: _calibrate groups on a column
            # of this frame, so a group the caller asked for would silently do
            # nothing whenever cross-fitting is on.
            group_column = self.settings.lgbm_calibration_group
            if group_column and group_column in held.columns:
                predicted[group_column] = held[group_column].to_numpy()
            collected.append(predicted)
        return pd.concat(collected, ignore_index=True) if collected else pd.DataFrame()

    def _calibrate(self, calibration: pd.DataFrame, quantiles: Sequence[float]) -> None:
        """Measure the correction the held-out tail supports.

        Two constructions are implemented because choosing between them
        needed a measurement, and the measurement contradicted the obvious
        reading of the evidence. An oracle computed on the test set says the
        median plus residual quantiles reaches 80% coverage at a *narrower*
        width than the boosters manage, which makes the outer boosters look
        worthless. But an oracle is not available at issuance, and the 30-day
        calibration tail does not carry the same information: residual spread
        grows with distance from the fit window, so offsets measured on the
        tail come out too narrow for the window being predicted. Measured over
        identical folds, median_residual reached 70.7% pooled and 65.9%
        per-hour, against 73.6% for booster_shift.

        So the boosters' conditional shape does earn its place, and the lesson
        recorded here is about the oracle rather than about the method.
        """
        self._shifts = {}
        self._offsets = {}
        self._pooled_offsets = {}
        if calibration.empty:
            return
        if self._oof.empty:
            raw = self._raw_predict(calibration, quantiles)
            actual = calibration[TARGET_COLUMN].to_numpy(dtype="float64")
        else:
            raw = self._oof
            actual = self._oof[TARGET_COLUMN].to_numpy(dtype="float64")
            calibration = self._oof

        if self.settings.lgbm_interval_method == "booster_shift":
            for quantile in sorted(quantiles):
                residual = pd.Series(actual - raw[quantile_column(quantile)].to_numpy()).dropna()
                self._shifts[quantile] = (
                    float(residual.quantile(quantile)) if not residual.empty else 0.0
                )
            return

        median = raw[quantile_column(self._median_quantile(quantiles))].to_numpy()
        frame = pd.DataFrame({"residual": actual - median}, index=calibration.index).dropna()
        if frame.empty:
            return
        for quantile in sorted(quantiles):
            self._pooled_offsets[quantile] = float(frame["residual"].quantile(quantile))

        group_column = self.settings.lgbm_calibration_group
        if not group_column or group_column not in calibration.columns:
            return
        frame[group_column] = calibration.loc[frame.index, group_column]
        minimum = self.settings.lgbm_calibration_min_group
        for key, group in frame.groupby(group_column):
            if len(group) < minimum:
                continue
            for quantile in sorted(quantiles):
                self._offsets[(key, quantile)] = float(group["residual"].quantile(quantile))

    @staticmethod
    def _median_quantile(quantiles: Sequence[float]) -> float:
        return min(quantiles, key=lambda value: abs(value - 0.5))

    def _offset_vector(self, features: pd.DataFrame, quantile: float) -> np.ndarray:
        """Per-row offset for one quantile, pooled where a group was thin."""
        pooled = self._pooled_offsets.get(quantile, 0.0)
        group_column = self.settings.lgbm_calibration_group
        if not self._offsets or not group_column or group_column not in features.columns:
            return np.full(len(features), pooled)
        return np.array(
            [
                self._offsets.get((key, quantile), pooled)
                for key in features[group_column].to_numpy()
            ]
        )

    def _train_boosters(
        self,
        fitting: pd.DataFrame,
        quantiles: Sequence[float],
        validation: pd.DataFrame | None = None,
        rounds: dict[float, int] | None = None,
    ) -> dict[float, lgb.Booster]:
        """One booster per quantile, early-stopped when a validation set is given.

        Separate from ``fit`` so the cross-fitting shadow models can reuse it
        with the same parameters and the same frozen categorical levels. If
        they built their boosters differently, their residuals would describe
        a different model than the one being calibrated.

        ``rounds`` is how the shadow models stay comparable. They have no
        validation set of their own -- their held-out block is needed for
        residuals -- so without it they would run the full round cap while
        the real model early-stops at roughly half that, and a more heavily
        fitted shadow produces residuals that are too large. Measured: with
        unmatched rounds, out-of-fold calibration overshot to 84.7% coverage
        against a nominal 80%.
        """
        design = self._prepare(fitting)
        target = fitting[TARGET_COLUMN].to_numpy(dtype="float64")
        categorical = sorted(self._categories)
        has_validation = validation is not None and not validation.empty
        if has_validation:
            valid_design = self._prepare(validation)
            valid_target = validation[TARGET_COLUMN].to_numpy(dtype="float64")

        boosters: dict[float, lgb.Booster] = {}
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
            boosters[quantile] = lgb.train(
                self._params(quantile),
                dataset,
                num_boost_round=(
                    rounds.get(quantile, self.settings.lgbm_num_boost_round)
                    if rounds
                    else self.settings.lgbm_num_boost_round
                ),
                valid_sets=valid_sets,
                callbacks=callbacks,
            )
        return boosters

    def fit(self, train: pd.DataFrame, quantiles: Sequence[float]) -> None:
        labelled = train.loc[train[TARGET_COLUMN].notna()]
        if labelled.empty:
            raise ValueError("no labelled rows to train on")
        self._features = model_features(labelled)
        self._freeze_categories(labelled)
        fitting, validation, calibration = self._split(labelled)

        self._boosters = self._train_boosters(fitting, quantiles, validation)
        self._best_rounds = {
            quantile: int(booster.best_iteration or booster.num_trees())
            for quantile, booster in self._boosters.items()
        }
        self._oof = self._out_of_fold_residuals(fitting, quantiles)
        self._calibrate(calibration, quantiles)
        logger.info(
            "fitted %d boosters on %d rows (%d validation, %d calibration, "
            "%d out-of-fold) and %d features; rounds used %s of %d; calibration %s",
            len(self._boosters),
            len(fitting),
            len(validation),
            len(calibration),
            len(self._oof),
            len(self._features),
            self._best_rounds,
            self.settings.lgbm_num_boost_round,
            self.calibration_summary(),
        )

    def predict(self, features: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        if not self._boosters:
            raise ValueError("the model must be fitted before it predicts")
        unknown = sorted(set(quantiles) - set(self._boosters))
        if unknown:
            raise KeyError(f"no booster was fitted for quantile(s): {unknown}")
        raw = self._raw_predict(features, quantiles)

        if self._shifts:
            result = raw.copy()
            for quantile in sorted(quantiles):
                result[quantile_column(quantile)] += self._shifts[quantile]
            return sort_quantiles(result, quantiles)

        if self._pooled_offsets:
            median = raw[quantile_column(self._median_quantile(quantiles))].to_numpy()
            result = pd.DataFrame(index=features.index)
            for quantile in sorted(quantiles):
                result[quantile_column(quantile)] = median + self._offset_vector(features, quantile)
            return sort_quantiles(result, quantiles)

        # Never calibrated: the training window was too short for a held-out
        # tail, and _split warned. Returning the raw boosters is the honest
        # fallback rather than a silent zero correction.
        return sort_quantiles(raw, quantiles)

    def detail(self) -> dict[str, object]:
        """What the fold record carries about this fit."""
        detail: dict[str, object] = {}
        if self._best_rounds:
            detail["best_rounds"] = {
                str(key): value for key, value in sorted(self._best_rounds.items())
            }
        if self._shifts:
            detail["quantile_shifts_mwh"] = {
                str(key): round(value, 2) for key, value in sorted(self._shifts.items())
            }
        detail["calibration_rows"] = len(self._oof)
        return detail

    def calibration_summary(self) -> dict[str, object]:
        """What the calibration step produced, for the log and the report."""
        corrections = self._shifts or self._pooled_offsets
        return {
            "method": self.settings.lgbm_interval_method,
            "group": self.settings.lgbm_calibration_group,
            "grouped_keys": len({key for key, _ in self._offsets}),
            "corrections_mwh": {
                str(key): round(value, 1) for key, value in sorted(corrections.items())
            },
        }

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
