"""Tests for the model layer and the walk-forward driver.

Synthetic matrices throughout, small enough that a real LightGBM fit runs in
well under a second. Fitting the actual library rather than a stub matters
here: the categorical-level freezing and the early-stopping split are
properties of how LightGBM is called, and a stub would assert nothing about
them.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from loadforecast.backtest.walkforward import (
    FOLD_COLUMN,
    MODEL_COLUMN,
    BacktestResult,
    fold_boundaries,
    staleness_days,
    trainable_rows,
    walk_forward,
)
from loadforecast.config import get_settings
from loadforecast.features.build import TARGET_COLUMN
from loadforecast.features.cutoff import latest_known_instant, target_hours_utc
from loadforecast.models.base import Forecaster, empty_predictions, sort_quantiles
from loadforecast.models.benchmarks import SeasonalNaive, official_reference
from loadforecast.models.lgbm import NON_FEATURE_COLUMNS, LightGBMQuantile, model_features

QUANTILES = (0.1, 0.5, 0.9)
FIRST_ISSUE = dt.date(2023, 1, 1)


def _matrix(days: int = 300, seed: int = 5) -> pd.DataFrame:
    """A feature matrix with the columns the models and the driver require."""
    rng = np.random.default_rng(seed)
    rows = []
    for offset in range(days):
        issue = FIRST_ISSUE + dt.timedelta(days=offset)
        hours = target_hours_utc(issue)
        local = hours.tz_convert("Europe/Istanbul")
        base = 35000 + 4000 * np.sin(2 * np.pi * local.hour / 24) + 20 * offset
        rows.append(
            pd.DataFrame(
                {
                    "ts_utc": hours,
                    "issue_date": issue,
                    "target_date": issue + dt.timedelta(days=1),
                    "hour_local": local.hour,
                    "day_of_week": local.day_of_week,
                    "month": local.month,
                    "fc_temperature": 15.0 + 8.0 * np.sin(2 * np.pi * offset / 365),
                    "load_lag_7d": base + rng.normal(0, 400, len(hours)),
                    "load_lag_2d": base + rng.normal(0, 300, len(hours)),
                    "holiday_type": "yok",
                    "is_holiday": False,
                    TARGET_COLUMN: base + rng.normal(0, 500, len(hours)),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def matrix() -> pd.DataFrame:
    return _matrix()


class TestSortQuantiles:
    def test_a_crossing_is_repaired(self) -> None:
        frame = pd.DataFrame({"p10": [5.0], "p50": [3.0], "p90": [4.0]})
        result = sort_quantiles(frame, QUANTILES)
        assert result.loc[0, ["p10", "p50", "p90"]].tolist() == [3.0, 4.0, 5.0]

    def test_the_input_is_not_mutated(self) -> None:
        frame = pd.DataFrame({"p10": [5.0], "p50": [3.0], "p90": [4.0]})
        sort_quantiles(frame, QUANTILES)
        # A model that edits the caller's frame makes a before-and-after
        # crossing measurement impossible.
        assert frame.loc[0, "p10"] == 5.0

    def test_already_ordered_rows_are_untouched(self) -> None:
        frame = pd.DataFrame({"p10": [1.0], "p50": [2.0], "p90": [3.0]})
        result = sort_quantiles(frame, QUANTILES)
        assert result.loc[0, ["p10", "p50", "p90"]].tolist() == [1.0, 2.0, 3.0]

    def test_a_missing_column_is_a_clear_error(self) -> None:
        with pytest.raises(KeyError, match="p90"):
            sort_quantiles(pd.DataFrame({"p10": [1.0], "p50": [2.0]}), QUANTILES)

    def test_empty_predictions_have_the_right_columns(self) -> None:
        frame = empty_predictions(pd.RangeIndex(3), QUANTILES)
        assert list(frame.columns) == ["p10", "p50", "p90"]
        assert frame.isna().all().all()


class TestSeasonalNaive:
    def test_it_satisfies_the_forecaster_protocol(self) -> None:
        assert isinstance(SeasonalNaive(), Forecaster)

    def test_the_median_tracks_the_weekly_lag(self, matrix: pd.DataFrame) -> None:
        model = SeasonalNaive()
        model.fit(matrix, QUANTILES)
        predicted = model.predict(matrix, QUANTILES)
        # The benchmark is last week's value plus a residual offset, so its
        # median must stay close to that lag rather than drift away from it.
        gap = (predicted["p50"] - matrix["load_lag_7d"]).abs().mean()
        assert gap < matrix[TARGET_COLUMN].std()

    def test_the_interval_is_ordered_and_has_width(self, matrix: pd.DataFrame) -> None:
        model = SeasonalNaive()
        model.fit(matrix, QUANTILES)
        predicted = model.predict(matrix, QUANTILES)
        assert (predicted["p90"] >= predicted["p10"]).all()
        assert (predicted["p90"] - predicted["p10"]).mean() > 0

    def test_an_unseen_hour_falls_back_to_the_pooled_residual(self, matrix: pd.DataFrame) -> None:
        trained = matrix.loc[matrix["hour_local"] != 3]
        model = SeasonalNaive()
        model.fit(trained, QUANTILES)
        predicted = model.predict(matrix.loc[matrix["hour_local"] == 3], QUANTILES)
        # Falling back to zero would present the point forecast as a
        # zero-width interval, which scores perfectly on width and lies.
        assert (predicted["p90"] - predicted["p10"]).min() > 0

    def test_predicting_before_fitting_is_refused(self, matrix: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="fitted"):
            SeasonalNaive().predict(matrix, QUANTILES)

    def test_fitting_with_no_usable_rows_is_refused(self, matrix: pd.DataFrame) -> None:
        blank = matrix.copy()
        blank[TARGET_COLUMN] = np.nan
        with pytest.raises(ValueError, match="no usable rows"):
            SeasonalNaive().fit(blank, QUANTILES)


class TestOfficialReference:
    def test_it_attaches_the_plan_for_the_target_hours(self, matrix: pd.DataFrame) -> None:
        plan = pd.Series(1234.0, index=pd.DatetimeIndex(matrix["ts_utc"]), name="load_plan_mwh")
        result = official_reference(matrix, plan)
        assert (result["official_mwh"] == 1234.0).all()

    def test_the_official_plan_is_never_a_model_feature(self, matrix: pd.DataFrame) -> None:
        # The gate puts the plan for the target day at 14:00 on D, after the
        # 10:00 issuance, so feeding it to the model would be a leak - and a
        # very flattering one, since it is a good forecast.
        plan = pd.Series(1234.0, index=pd.DatetimeIndex(matrix["ts_utc"]))
        result = official_reference(matrix, plan)
        assert "official_mwh" in result.columns
        assert "official_mwh" not in model_features(result)
        assert "official_mwh" in NON_FEATURE_COLUMNS


class TestLightGBMQuantile:
    def test_it_satisfies_the_forecaster_protocol(self) -> None:
        assert isinstance(LightGBMQuantile(), Forecaster)

    def test_it_fits_and_predicts_an_ordered_interval(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        model.fit(matrix, QUANTILES)
        predicted = model.predict(matrix.head(48), QUANTILES)
        assert list(predicted.columns) == ["p10", "p50", "p90"]
        assert (predicted["p90"] >= predicted["p50"]).all()
        assert (predicted["p50"] >= predicted["p10"]).all()

    def test_the_three_way_split_is_ordered_and_disjoint(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        fitting, validation, calibration = model._split(matrix)
        assert fitting["issue_date"].max() < validation["issue_date"].min()
        assert validation["issue_date"].max() < calibration["issue_date"].min()
        settings = get_settings()
        assert validation["issue_date"].nunique() == settings.lgbm_validation_days
        assert calibration["issue_date"].nunique() == settings.lgbm_calibration_days

    def test_a_short_window_degrades_instead_of_failing(self) -> None:
        model = LightGBMQuantile()
        fitting, validation, calibration = model._split(_matrix(days=10))
        assert len(fitting) == 240
        assert validation.empty
        assert calibration.empty

    def test_calibration_shifts_are_measured_and_applied(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        model.fit(matrix, QUANTILES)
        assert set(model._shifts) == set(QUANTILES)
        head = matrix.head(24)
        raw = model._raw_predict(head, QUANTILES)
        calibrated = model.predict(head, QUANTILES)
        # The shift for a quantile must actually move that quantile.
        moved = (calibrated["p10"] - raw["p10"]).abs().mean()
        assert moved == pytest.approx(abs(model._shifts[0.1]), rel=1e-6)

    def test_an_unseen_categorical_level_does_not_crash(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        model.fit(matrix, QUANTILES)
        novel = matrix.head(24).copy()
        novel["holiday_type"] = "idari_izin"
        # The calendar can present a holiday type the training window never
        # held; re-deriving category codes at predict time would remap every
        # level, so the fitted levels are reapplied and this becomes missing.
        predicted = model.predict(novel, QUANTILES)
        assert predicted.notna().all().all()

    def test_feature_list_excludes_identifiers_and_evaluation_keys(
        self, matrix: pd.DataFrame
    ) -> None:
        tagged = matrix.copy()
        tagged["season"] = "kis"
        tagged["day_kind"] = "is_gunu"
        features = model_features(tagged)
        for name in ("ts_utc", "issue_date", "target_date", TARGET_COLUMN, "season", "day_kind"):
            assert name not in features

    def test_predicting_before_fitting_is_refused(self, matrix: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="fitted"):
            LightGBMQuantile().predict(matrix, QUANTILES)

    def test_an_unfitted_quantile_is_refused(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        model.fit(matrix, (0.5,))
        with pytest.raises(KeyError, match=r"0\.9"):
            model.predict(matrix.head(24), (0.5, 0.9))

    def test_fitting_with_no_labels_is_refused(self, matrix: pd.DataFrame) -> None:
        blank = matrix.copy()
        blank[TARGET_COLUMN] = np.nan
        with pytest.raises(ValueError, match="no labelled rows"):
            LightGBMQuantile().fit(blank, QUANTILES)

    def test_importance_needs_a_fit(self) -> None:
        with pytest.raises(ValueError, match="fitted"):
            LightGBMQuantile().importance()

    def test_importance_ranks_the_features(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        model.fit(matrix, QUANTILES)
        table = model.importance()
        assert "mean_gain" in table.columns
        assert table["mean_gain"].is_monotonic_decreasing


class TestTargetSideGate:
    """The leak that `issue_date < B` would admit, and the gate that stops it."""

    def test_labels_after_the_consumption_cutoff_are_excluded(self, matrix: pd.DataFrame) -> None:
        issuance = dt.date(2023, 6, 1)
        cutoff = latest_known_instant("consumption", issuance)
        gated = trainable_rows(matrix, issuance)
        assert (gated["ts_utc"] <= cutoff).all()

    def test_the_obvious_filter_would_have_leaked(self, matrix: pd.DataFrame) -> None:
        issuance = dt.date(2023, 6, 1)
        cutoff = latest_known_instant("consumption", issuance)
        naive = matrix.loc[(matrix["issue_date"] < issuance) & matrix[TARGET_COLUMN].notna()]
        gated = trainable_rows(matrix, issuance)
        leaked = naive.loc[~naive.index.isin(gated.index)]
        # Those rows are labelled with the afternoon of the very day the
        # model is about to forecast.
        assert not leaked.empty
        assert (leaked["ts_utc"] > cutoff).all()
        assert set(leaked["target_date"]) == {issuance}

    def test_unlabelled_rows_are_excluded(self, matrix: pd.DataFrame) -> None:
        holed = matrix.copy()
        holed.loc[holed.index[:100], TARGET_COLUMN] = np.nan
        gated = trainable_rows(holed, dt.date(2023, 6, 1))
        assert gated[TARGET_COLUMN].notna().all()


class TestFoldBoundaries:
    def test_days_are_partitioned_in_order(self) -> None:
        days = [FIRST_ISSUE + dt.timedelta(days=n) for n in range(7)]
        folds = fold_boundaries(days, 3)
        assert [len(fold) for fold in folds] == [3, 3, 1]
        assert folds[0][0] == days[0]
        assert folds[-1][-1] == days[-1]

    def test_every_day_appears_exactly_once(self) -> None:
        days = [FIRST_ISSUE + dt.timedelta(days=n) for n in range(40)]
        flattened = [day for fold in fold_boundaries(days, 7) for day in fold]
        assert flattened == days

    def test_a_cadence_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            fold_boundaries([FIRST_ISSUE], 0)


class TestWalkForward:
    def _run(self, matrix: pd.DataFrame, **kwargs) -> BacktestResult:
        defaults = {
            "quantiles": QUANTILES,
            "start": dt.date(2023, 9, 1),
            "end": dt.date(2023, 9, 30),
            "retrain_every_days": 30,
            "min_train_days": 180,
        }
        return walk_forward(matrix, SeasonalNaive, **{**defaults, **kwargs})

    def test_it_scores_the_window_and_records_the_folds(self, matrix: pd.DataFrame) -> None:
        result = self._run(matrix)
        assert result.predictions["issue_date"].nunique() == 30
        assert len(result.folds) == 1
        assert result.fold_table.loc[0, "predicted_days"] == 30
        assert (result.predictions[MODEL_COLUMN] == "seasonal_naive").all()

    def test_no_fold_trains_on_a_row_it_predicts(self, matrix: pd.DataFrame) -> None:
        """The property the whole module exists for, asserted on the output.

        Scoped per fold, which is the correct statement: a later fold may
        legitimately train on an earlier fold's test period, because by the
        time it is fitted those hours have genuinely been published. What
        must never happen is a fold training on the hours it is about to be
        scored on.
        """
        result = self._run(matrix, start=dt.date(2023, 8, 1), end=dt.date(2023, 10, 29))
        assert len(result.folds) >= 2, "need several folds for this to mean anything"
        for record in result.folds:
            own = result.predictions.loc[result.predictions[FOLD_COLUMN] == record.fold, "ts_utc"]
            train = trainable_rows(matrix, record.fitted_on)
            overlap = set(own) & set(train["ts_utc"])
            assert not overlap, (
                f"fold {record.fold} trained on {len(overlap)} of the hours it scored"
            )

    def test_a_later_fold_may_train_on_an_earlier_fold_test_period(
        self, matrix: pd.DataFrame
    ) -> None:
        # The other half of the statement above: forbidding this would make
        # the backtest pessimistic in a way production is not, because by
        # August's end August really is observed.
        result = self._run(matrix, start=dt.date(2023, 8, 1), end=dt.date(2023, 10, 29))
        first, second = result.folds[0], result.folds[1]
        scored_by_first = set(
            result.predictions.loc[result.predictions[FOLD_COLUMN] == first.fold, "ts_utc"]
        )
        later_training = set(trainable_rows(matrix, second.fitted_on)["ts_utc"])
        assert scored_by_first & later_training

    def test_a_thin_fold_is_skipped_and_counted(self, matrix: pd.DataFrame) -> None:
        result = self._run(matrix, min_train_days=100000)
        assert result.predictions.empty
        assert len(result.skipped) == 30
        assert "trainable days" in next(iter(result.skipped.values()))

    def test_an_empty_window_is_a_clear_error(self, matrix: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="no issuance days"):
            self._run(matrix, start=dt.date(2030, 1, 1), end=dt.date(2030, 1, 2))

    def test_staleness_never_exceeds_the_cadence(self, matrix: pd.DataFrame) -> None:
        result = self._run(matrix, start=dt.date(2023, 8, 1), end=dt.date(2023, 10, 29))
        stale = staleness_days(result)
        assert stale.min() == 0
        assert stale.max() <= 29

    def test_staleness_of_an_empty_result_is_empty(self, matrix: pd.DataFrame) -> None:
        result = self._run(matrix, min_train_days=100000)
        assert staleness_days(result).empty

    def test_lightgbm_runs_through_the_driver(self, matrix: pd.DataFrame) -> None:
        result = walk_forward(
            matrix,
            LightGBMQuantile,
            QUANTILES,
            dt.date(2023, 9, 1),
            dt.date(2023, 9, 15),
            30,
            min_train_days=180,
        )
        assert result.predictions["p50"].notna().all()
        assert "best_rounds" in result.fold_table.columns


class TestCalibrationConstructions:
    """The three ways the interval can be built, and the switch between them."""

    def test_booster_shift_is_the_default(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile()
        model.fit(matrix, QUANTILES)
        assert model.calibration_summary()["method"] == "booster_shift"
        assert set(model._shifts) == set(QUANTILES)
        assert not model._pooled_offsets

    def test_median_residual_anchors_on_the_median(self, matrix: pd.DataFrame) -> None:
        settings = get_settings().model_copy(update={"lgbm_interval_method": "median_residual"})
        model = LightGBMQuantile(settings)
        model.fit(matrix, QUANTILES)
        assert set(model._pooled_offsets) == set(QUANTILES)
        assert not model._shifts
        head = matrix.head(24)
        raw = model._raw_predict(head, QUANTILES)
        predicted = model.predict(head, QUANTILES)
        expected = raw["p50"] + model._pooled_offsets[0.1]
        assert predicted["p10"].to_numpy() == pytest.approx(expected.to_numpy())

    def test_grouped_offsets_vary_by_hour(self, matrix: pd.DataFrame) -> None:
        settings = get_settings().model_copy(
            update={
                "lgbm_interval_method": "median_residual",
                "lgbm_calibration_group": "hour_local",
                "lgbm_calibration_min_group": 5,
            }
        )
        model = LightGBMQuantile(settings)
        model.fit(matrix, QUANTILES)
        assert model.calibration_summary()["grouped_keys"] == 24
        widths = model.predict(matrix.head(24), QUANTILES)
        assert (widths["p90"] - widths["p10"]).nunique() > 1

    def test_a_thin_group_falls_back_to_the_pooled_offset(self, matrix: pd.DataFrame) -> None:
        settings = get_settings().model_copy(
            update={
                "lgbm_interval_method": "median_residual",
                "lgbm_calibration_group": "hour_local",
                "lgbm_calibration_min_group": 10_000,
            }
        )
        model = LightGBMQuantile(settings)
        model.fit(matrix, QUANTILES)
        # Estimating a tail quantile from a handful of points is worse than
        # pooling, so no group qualifies and every row gets the pooled value.
        assert model.calibration_summary()["grouped_keys"] == 0
        offsets = model._offset_vector(matrix.head(24), 0.1)
        assert np.allclose(offsets, model._pooled_offsets[0.1])

    def test_an_uncalibrated_model_returns_the_raw_boosters(self, matrix: pd.DataFrame) -> None:
        settings = get_settings().model_copy(
            update={"lgbm_validation_days": 0, "lgbm_calibration_days": 0}
        )
        model = LightGBMQuantile(settings)
        model.fit(matrix, QUANTILES)
        head = matrix.head(24)
        raw = sort_quantiles(model._raw_predict(head, QUANTILES), QUANTILES)
        assert model.predict(head, QUANTILES)["p10"].to_numpy() == pytest.approx(
            raw["p10"].to_numpy()
        )


class TestOutOfFoldCalibration:
    """Cross-fitting replaces calendar distance with genuine out-of-sample rows."""

    def _settings(self, blocks: int):
        return get_settings().model_copy(update={"lgbm_calibration_folds": blocks})

    def test_cross_fitting_collects_held_out_rows(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile(self._settings(3))
        model.fit(matrix, QUANTILES)
        assert not model._oof.empty
        assert TARGET_COLUMN in model._oof.columns
        assert {"p10", "p50", "p90"}.issubset(model._oof.columns)

    def test_zero_blocks_keeps_the_adjacent_tail(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile(self._settings(0))
        model.fit(matrix, QUANTILES)
        assert model._oof.empty

    def test_blocks_too_thin_fall_back_to_the_adjacent_tail(self) -> None:
        # Splitting 190 fitting days fifty ways gives blocks of three days,
        # whose shadow models would describe something much weaker than the
        # model being calibrated.
        model = LightGBMQuantile(self._settings(50))
        model.fit(_matrix(days=250), QUANTILES)
        assert model._oof.empty
        assert model._shifts, "it must still calibrate, just on the tail"

    def test_cross_fitting_without_a_fit_is_refused(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile(self._settings(3))
        with pytest.raises(ValueError, match="feature list"):
            model._out_of_fold_residuals(matrix, QUANTILES)

    def test_out_of_fold_residuals_demand_a_wider_interval(self, matrix: pd.DataFrame) -> None:
        """The measured reason cross-fitting exists.

        The adjacent calibration tail sits beside the rows the boosters were
        early-stopped on, so its residuals are optimistically small. Genuine
        out-of-sample residuals are wider, and the correction they imply is
        correspondingly larger. If this ever stopped holding, the adjacent
        tail would be the better choice and this code should go.
        """
        adjacent = LightGBMQuantile(self._settings(0))
        adjacent.fit(matrix, QUANTILES)
        crossed = LightGBMQuantile(self._settings(3))
        crossed.fit(matrix, QUANTILES)

        def widening(model: LightGBMQuantile) -> float:
            return model._shifts[0.9] - model._shifts[0.1]

        assert widening(crossed) > widening(adjacent)

    def test_the_summary_records_which_construction_ran(self, matrix: pd.DataFrame) -> None:
        model = LightGBMQuantile(self._settings(3))
        model.fit(matrix, QUANTILES)
        summary = model.calibration_summary()
        assert summary["method"] == "booster_shift"
        assert set(summary["corrections_mwh"]) == {"0.1", "0.5", "0.9"}

    def test_grouping_survives_cross_fitting(self, matrix: pd.DataFrame) -> None:
        """The two calibration settings must compose, not cancel.

        _calibrate groups on a column of the residual frame. Cross-fitting
        builds that frame itself, so a grouping column it failed to carry
        through would turn lgbm_calibration_group off with no warning -- the
        caller would set it, read no error, and get pooled offsets.
        """
        settings = get_settings().model_copy(
            update={
                "lgbm_calibration_folds": 3,
                "lgbm_interval_method": "median_residual",
                "lgbm_calibration_group": "hour_local",
                "lgbm_calibration_min_group": 5,
            }
        )
        model = LightGBMQuantile(settings)
        model.fit(matrix, QUANTILES)
        assert not model._oof.empty, "the premise: cross-fitting really ran"
        assert "hour_local" in model._oof.columns
        assert model.calibration_summary()["grouped_keys"] == 24

    def test_a_weakly_trained_shadow_is_left_out(self, matrix: pd.DataFrame) -> None:
        """Only blocks whose shadow resembles the real model are collected.

        With three blocks the shadows see a third and two thirds of the
        window. Measured, the third-of-the-window shadow demanded a band
        roughly 30% wider than the two-thirds one at the same issuance, so
        pooling it inflates the interval on both counts: a weaker model, and
        in an expanding window an older regime.
        """
        pooled = LightGBMQuantile(
            self._settings(3).model_copy(update={"lgbm_calibration_min_shadow_fraction": 0.0})
        )
        pooled.fit(matrix, QUANTILES)
        guarded = LightGBMQuantile(
            self._settings(3).model_copy(update={"lgbm_calibration_min_shadow_fraction": 0.5})
        )
        guarded.fit(matrix, QUANTILES)

        assert not guarded._oof.empty, "the guard must not switch cross-fitting off"
        assert len(guarded._oof) < len(pooled._oof)

        def widening(model: LightGBMQuantile) -> float:
            return model._shifts[0.9] - model._shifts[0.1]

        assert widening(guarded) < widening(pooled)

    def test_a_fraction_above_every_block_falls_back_to_the_tail(
        self, matrix: pd.DataFrame
    ) -> None:
        # No shadow can see the whole window, so none qualifies; the model
        # must still calibrate rather than ship an uncorrected interval.
        model = LightGBMQuantile(
            self._settings(3).model_copy(update={"lgbm_calibration_min_shadow_fraction": 1.0})
        )
        model.fit(matrix, QUANTILES)
        assert model._oof.empty
        assert model._shifts, "it must still calibrate, just on the tail"
