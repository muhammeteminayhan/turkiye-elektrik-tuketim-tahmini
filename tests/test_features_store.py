"""Tests for building and storing the feature matrix.

This module exists because the matrix used to be produced by a script
outside the package: two modules read the file and nothing shipped could
write it. These tests pin the two properties that gap cost -- that a rebuild
is possible at all, and that it carries the official benchmark column the
backtest and the report compare against.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from loadforecast.config import ISTANBUL, get_settings
from loadforecast.features import build, store
from loadforecast.features.build import FeatureInputs
from loadforecast.models.benchmarks import OFFICIAL_COLUMN


def _settings():
    return get_settings().model_copy(update={"model_start_date": dt.date(2024, 1, 2)})


@pytest.fixture
def inputs() -> FeatureInputs:
    index = pd.date_range(
        pd.Timestamp(dt.date(2024, 1, 1), tz="UTC"),
        pd.Timestamp(dt.date(2024, 3, 31), tz="UTC"),
        freq="h",
    )
    local_hour = index.tz_convert(ISTANBUL).hour
    consumption = pd.Series(
        30000.0 + 5000.0 * np.sin(2 * np.pi * local_hour / 24),
        index=index,
        name="consumption_mwh",
    )
    temperature = pd.Series(
        12.0 + 5.0 * np.sin(2 * np.pi * np.arange(len(index)) / (24 * 365)),
        index=index,
        name="temperature_2m",
    )
    return FeatureInputs(
        consumption=consumption,
        forecast_temperature=temperature,
        archive_temperature=temperature + 0.25,
        calendar=build.load_calendar(),
    )


class TestRebuild:
    def test_the_matrix_lands_where_the_readers_look(self, tmp_path, inputs) -> None:
        summary = store.rebuild(
            settings=_settings(), inputs=inputs, root=tmp_path, raw_root=tmp_path / "absent"
        )
        assert summary["path"] == store.matrix_path(tmp_path)
        assert store.matrix_path(tmp_path).exists()
        assert summary["rows"] > 0

    def test_the_skipped_days_are_written_beside_it(self, tmp_path, inputs) -> None:
        """A run that served fewer issuances than the last must be visible.

        Logging the skips and moving on makes a shrinking matrix look like a
        normal day; a stored count does not.
        """
        store.rebuild(
            settings=_settings(), inputs=inputs, root=tmp_path, raw_root=tmp_path / "absent"
        )
        summary = json.loads((tmp_path / store.SKIPPED_FILENAME).read_text(encoding="utf-8"))
        assert summary["issuances_requested"] >= summary["issuances_served"]
        assert isinstance(summary["skipped"], dict)

    def test_a_missing_load_plan_does_not_stop_the_build(self, tmp_path, inputs) -> None:
        # The official plan is a benchmark, not an input; a fresh checkout
        # that has not ingested it must still get a usable matrix.
        summary = store.rebuild(
            settings=_settings(), inputs=inputs, root=tmp_path, raw_root=tmp_path / "absent"
        )
        assert summary["official_hours"] == 0
        assert summary["rows"] > 0

    def test_a_stored_load_plan_becomes_the_benchmark_column(self, tmp_path, inputs) -> None:
        from loadforecast.ingest.storage import write_series

        hours = pd.date_range(
            pd.Timestamp(dt.date(2024, 1, 1), tz="UTC"),
            pd.Timestamp(dt.date(2024, 3, 31), tz="UTC"),
            freq="h",
        )
        plan = pd.DataFrame({"ts_utc": hours, "load_plan_mwh": 31000.0})
        write_series(plan, tmp_path / "epias", "load_plan")

        summary = store.rebuild(
            settings=_settings(), inputs=inputs, root=tmp_path, raw_root=tmp_path
        )
        matrix = store.load(tmp_path)
        assert OFFICIAL_COLUMN in matrix.columns
        assert summary["official_hours"] > 0
        assert (matrix[OFFICIAL_COLUMN].dropna() == 31000.0).all()


class TestLoad:
    def test_a_missing_matrix_says_how_to_make_one(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="build-features"):
            store.load(tmp_path)

    def test_a_round_trip_keeps_the_rows(self, tmp_path, inputs) -> None:
        summary = store.rebuild(
            settings=_settings(), inputs=inputs, root=tmp_path, raw_root=tmp_path / "absent"
        )
        assert len(store.load(tmp_path)) == summary["rows"]


class TestAMissingWeatherProductIsNamed:
    """What a wrong workflow change cost, turned into a sentence.

    Narrowing the daily ingest to the forecast product left the archive
    unfetched. The matrix needs it -- obs_temp_mean_24h and obs_temp_lag_2d
    are built from it, gated so only the published past gets through -- but
    the absence arrived as an empty Series with a RangeIndex, and the first
    comparison against the cutoff raised "'<=' not supported between
    instances of numpy.ndarray and Timestamp" an hour into the job.
    """

    def test_an_absent_archive_product_raises_and_says_which(self, tmp_path) -> None:
        import pandas as pd
        import pytest

        from loadforecast.features.build import FeatureGapError, FeatureInputs
        from loadforecast.ingest.storage import write_series

        raw = tmp_path / "raw"
        hours = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        write_series(
            pd.DataFrame({"ts_utc": hours, "consumption_mwh": 35000.0}),
            raw / "epias",
            "consumption",
        )
        write_series(
            pd.DataFrame({"ts_utc": hours, "province": "Istanbul", "temperature_2m": 10.0}),
            raw / "weather",
            "forecast",
            key_columns=["ts_utc", "province"],
        )
        with pytest.raises(FeatureGapError, match="archive"):
            FeatureInputs.load(root=raw, weights=pd.Series({"Istanbul": 1.0}))

    def test_an_absent_forecast_product_raises_too(self, tmp_path) -> None:
        import pandas as pd
        import pytest

        from loadforecast.features.build import FeatureGapError, FeatureInputs
        from loadforecast.ingest.storage import write_series

        raw = tmp_path / "raw"
        hours = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
        write_series(
            pd.DataFrame({"ts_utc": hours, "consumption_mwh": 35000.0}),
            raw / "epias",
            "consumption",
        )
        write_series(
            pd.DataFrame({"ts_utc": hours, "province": "Istanbul", "temperature_2m": 10.0}),
            raw / "weather",
            "archive",
            key_columns=["ts_utc", "province"],
        )
        with pytest.raises(FeatureGapError, match="forecast"):
            FeatureInputs.load(root=raw, weights=pd.Series({"Istanbul": 1.0}))
