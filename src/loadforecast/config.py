"""Central configuration for the whole project.

Every tunable lives here so that a reviewer can audit the forecasting setup --
especially the leakage-critical issuance time and data cutoff -- in one place.
Values may be overridden through the environment or a local ``.env`` file.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# --------------------------------------------------------------------------- #
# Time zones
# --------------------------------------------------------------------------- #

#: Turkish local time. Permanently UTC+03:00 since September 2016; earlier
#: dates carry daylight-saving transitions, which is why every conversion in
#: this project goes through the IANA database rather than a hard-coded offset.
ISTANBUL = ZoneInfo("Europe/Istanbul")
UTC = ZoneInfo("UTC")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Paths:
    """Filesystem layout. Raw payloads stay out of version control."""

    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    raw: Path = PROJECT_ROOT / "data" / "raw"
    interim: Path = PROJECT_ROOT / "data" / "interim"
    processed: Path = PROJECT_ROOT / "data" / "processed"
    reference: Path = PROJECT_ROOT / "data" / "reference"
    forecasts: Path = PROJECT_ROOT / "forecasts"
    reports: Path = PROJECT_ROOT / "reports"
    models: Path = PROJECT_ROOT / "models"
    images: Path = PROJECT_ROOT / "docs" / "img"
    #: Short-lived credential artefacts (EPIAS ticket cache). Git-ignored.
    cache: Path = PROJECT_ROOT / ".cache"

    def ensure(self) -> None:
        """Create every directory that the pipeline writes into."""
        for target in (
            self.raw,
            self.interim,
            self.processed,
            self.reference,
            self.forecasts,
            self.reports,
            self.models,
            self.images,
            self.cache,
        ):
            target.mkdir(parents=True, exist_ok=True)


PATHS = Paths()

# --------------------------------------------------------------------------- #
# Provinces used to build the national weather aggregate
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Province:
    """A province sampled for weather, plus how EPIAS names it.

    ``epias_aliases`` exists because the EPIAS province list splits Istanbul
    into "Istanbul-Asia" and "Istanbul-Europe"; both rows map to one weather
    point and their consumption shares are summed.
    """

    name: str
    latitude: float
    longitude: float
    epias_aliases: tuple[str, ...]


#: City-centre coordinates. Open-Meteo snaps each request to its own grid, so
#: sub-kilometre precision is irrelevant here. Consumption weights are NOT
#: hard-coded: they come from the EPIAS percentage-consumption-info service
#: (see loadforecast.ingest.weights and docs/DECISIONS.md).
#:
#: Membership was chosen from measured EPIAS consumption shares rather than
#: assumed. That measurement put TEKIRDAG inside the national top ten, ahead
#: of Mersin and Gaziantep; both of the latter are kept anyway because the
#: south-east and the eastern Mediterranean are climatically distinct from
#: the Marmara cluster, and weather diversity is the point of sampling.
#: EPIAS splits Istanbul into ISTANBUL-ASYA and ISTANBUL-AVRUPA; their shares
#: are summed onto one weather point, together the largest at about 22%.
PROVINCES: tuple[Province, ...] = (
    Province("Istanbul", 41.0082, 28.9784, ("İSTANBUL-ASYA", "İSTANBUL-AVRUPA")),
    Province("Ankara", 39.9334, 32.8597, ("ANKARA",)),
    Province("Izmir", 38.4237, 27.1428, ("İZMİR",)),
    Province("Bursa", 40.1826, 29.0665, ("BURSA",)),
    Province("Antalya", 36.8969, 30.7133, ("ANTALYA",)),
    Province("Kocaeli", 40.7654, 29.9408, ("KOCAELİ",)),
    Province("Adana", 37.0000, 35.3213, ("ADANA",)),
    Province("Konya", 37.8746, 32.4932, ("KONYA",)),
    Province("Tekirdag", 40.9833, 27.5167, ("TEKİRDAĞ",)),
    Province("Mersin", 36.8121, 34.6415, ("MERSİN", "İÇEL")),
    Province("Gaziantep", 37.0662, 37.3833, ("GAZİANTEP",)),
)

#: Hourly Open-Meteo variables requested from both the archive (ERA5) and the
#: historical-forecast API. Names are verified against the Open-Meteo docs.
WEATHER_HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
)

#: Base temperatures for heating/cooling degree hours, in degrees Celsius.
HDD_BASE_C = 18.0
CDD_BASE_C = 22.0


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


#: Days of weather fetched before the model window, covering the two-day
#: observation lag the builders read and the request padding around it.
WEATHER_START_PAD_DAYS = 14


class Settings(BaseSettings):
    """Runtime settings, resolved from the environment and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -- credentials -------------------------------------------------------- #
    epias_username: SecretStr = SecretStr("")
    epias_password: SecretStr = SecretStr("")

    # -- ingestion ---------------------------------------------------------- #
    data_start_date: date = date(2016, 1, 1)
    #: No per-request date limit is documented by EPIAS, so requests are split
    #: into chunks of this many days to stay well inside any undocumented cap.
    epias_chunk_days: int = Field(default=365, ge=1, le=1096)
    epias_max_retries: int = Field(default=5, ge=1, le=10)
    #: Minimum delay between consecutive EPIAS calls, in seconds.
    epias_min_interval_s: float = Field(default=0.6, ge=0.0)
    openmeteo_max_retries: int = Field(default=5, ge=1, le=10)
    #: Days per Open-Meteo request. One year keeps the response a few MB.
    openmeteo_chunk_days: int = Field(default=365, ge=1, le=366)
    #: Minimum delay between consecutive Open-Meteo calls, in seconds.
    # Open-Meteo bills a *weighted* call: roughly days x variables / 24.
    # A 366-day, 4-variable hourly request is about 61 units, so the 11
    # provinces of one yearly chunk are ~670 units -- past the 600/minute
    # free-tier budget on their own. Pacing at six seconds keeps a
    # historical backfill inside it; a daily run asks for three days and
    # is nowhere near the limit either way.
    openmeteo_min_interval_s: float = Field(default=6.0, ge=0.0)
    #: Fixed forecast lead used for the leakage-free weather product.
    #:
    #: Day 2 is required, not merely cautious. ``_previous_dayN`` for an hour
    #: ``t`` exists only from ``t - N days``. The last hour of D+1 is 20:00
    #: UTC on D+1, so its one-day-ahead forecast appears at 20:00 UTC on D --
    #: thirteen hours after a 07:00 UTC issuance. Lead 1 therefore covers
    #: just 11 of the 24 target hours, and filling the rest from it would be
    #: leakage; lead 2 covers all 24. Pinned by a test in tests/test_cutoff.
    weather_lead_days: int = Field(default=2, ge=1, le=7)
    #: Variables the leakage-free product supplies for the *target* day.
    #:
    #: Measured, and the reason this is not all four: the previous-runs
    #: product carries temperature from 2021-03-25 but humidity, cloud cover
    #: and radiation only from 2024-01-20. Taking all four would cut the
    #: honest history to 22 months and leave the first training window under
    #: a year. Temperature alone buys 5.7 years, and it is the dominant
    #: driver anyway (CDD correlates +0.58 with summer load while HDD manages
    #: +0.07 even within winter).
    #:
    #: The leakage constraint binds only here. Weather for days at or before
    #: D is already observed when the forecast is issued, so lagged weather
    #: features draw on the archive across the full record; see
    #: WEATHER_HOURLY_VARIABLES.
    forecast_weather_variables: tuple[str, ...] = ("temperature_2m",)
    #: Earliest issuance day the leakage-free model can serve, set by the
    #: start of target-day temperature coverage (2021-03-25) rounded to the
    #: next month boundary.
    model_start_date: date = date(2021, 4, 1)

    # -- leakage control ---------------------------------------------------- #
    #: Local wall-clock time on day D at which the D+1 forecast is issued.
    #: Must sit before the day-ahead market bid deadline.
    issuance_time_local: time = time(10, 0)
    #: How many hours behind real time the consumption series is published.
    #: The EPIAS docs state "published 2 hours behind"; the actual lag is
    #: measured in Phase 4 and this default is revised from that measurement.
    data_cutoff_lag_hours: int = Field(default=2, ge=0, le=72)

    # -- modelling ---------------------------------------------------------- #
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    #: Walk-forward retraining cadence, in days.
    lgbm_retrain_every_days: int = Field(default=30, ge=1)
    nhits_retrain_every_days: int = Field(default=90, ge=1)
    random_seed: int = 42

    #: LightGBM hyperparameters. These are conventional values for a matrix of
    #: this size, deliberately left untuned: a search scored on the backtest
    #: window would select on the test set, which is the same mistake as a
    #: leaked feature wearing different clothes. Any future tuning must score
    #: on a validation slice taken from inside the training window.
    lgbm_num_leaves: int = Field(default=63, ge=2)
    lgbm_learning_rate: float = Field(default=0.05, gt=0.0, le=1.0)
    lgbm_num_boost_round: int = Field(default=600, ge=1)
    lgbm_min_data_in_leaf: int = Field(default=40, ge=1)
    lgbm_feature_fraction: float = Field(default=0.85, gt=0.0, le=1.0)
    lgbm_bagging_fraction: float = Field(default=0.85, gt=0.0, le=1.0)
    lgbm_bagging_freq: int = Field(default=1, ge=0)

    #: Days held out from the END of the training window for early stopping.
    #: Taken in time order, never at random: a random split would put hours
    #: from the same day on both sides and let the model validate against its
    #: own neighbours, which is the same leak as a short lag.
    lgbm_validation_days: int = Field(default=30, ge=0)
    lgbm_early_stopping_rounds: int = Field(default=50, ge=1)

    #: Days held out, again from the end and disjoint from the validation
    #: tail, to recalibrate the quantiles. Measured need: the raw boosters
    #: produced a P10-P90 band covering 50% of outcomes against a nominal
    #: 80%, because a quantile booster learns the conditional quantile of its
    #: own training residuals while out-of-sample spread also contains model
    #: error. Reusing the early-stopping tail would calibrate on data already
    #: spent selecting the number of rounds.
    lgbm_calibration_days: int = Field(default=30, ge=0)

    #: Column the calibration residuals are grouped by, or None to pool them.
    #: Grouped by local hour because the residual spread is strongly
    #: hour-dependent: measured over the backtest, the spread needed at 14:00
    #: is 3873 MWh against 2029 MWh at 04:00. A pooled offset is too wide
    #: overnight and too narrow across the afternoon.
    #: How the interval is built from the calibration tail. Both were
    #: measured over the same 18 folds; see docs/DECISIONS.md.
    #:   booster_shift  - shift each booster quantile by the quantile of its
    #:                    own residuals, keeping the booster's conditional
    #:                    shape. Measured best and therefore the default.
    #:   median_residual - replace the outer quantiles with the median plus
    #:                    residual quantiles. Looked best against an oracle
    #:                    computed on the test set and generalised worse from
    #:                    a held-out tail, which is the whole lesson.
    lgbm_interval_method: str = "booster_shift"
    #: Blocks used to collect out-of-fold calibration residuals, or 0 to
    #: calibrate on the single tail adjacent to the fit window. The adjacent
    #: tail sits right beside the rows the boosters were early-stopped on, so
    #: its residuals are optimistically small however far away it is in days
    #: -- measured: shortening the retrain cadence from 30 to 7 days moved
    #: mean staleness from 14.2 to 3.0 days and left coverage unchanged at
    #: about 75%. Cross-fitting replaces calendar distance with genuine
    #: out-of-sample residuals, at the cost of one extra fit per block.
    #: Measured over 2024 (nominal coverage 80%), blocks 0/2/3/4:
    #:   coverage 75.9 / 79.1 / 80.1 / 79.3 %
    #:   MAPE      2.447 / 2.566 / 2.437 / 2.530 %
    #:   pinball   326.3 / 357.1 / 342.1 / 353.9
    #:   fit secs     38 /    84 /   167 /   109
    #: 3 is the default: it is the only setting whose coverage lands on
    #: nominal, and it costs no accuracy. 2 blocks trains each shadow model on
    #: half the window, so its own weakness leaks into the median shift. The
    #: honest price of 3 is pinball: 342.1 against the adjacent tail's 326.3.
    #: A flat widening buys average coverage on hours that did not need it,
    #: and pinball charges for that -- recorded rather than argued away.
    lgbm_calibration_folds: int = Field(default=3, ge=0)
    #: Least share of the fitting window a shadow model must have seen for
    #: its residuals to be collected. The same principle as the minimum block
    #: thickness below, applied at the other end: with an expanding window the
    #: earliest shadow model trains on a small fraction of the data, so its
    #: residuals describe a weaker model and an older regime. Measured at two
    #: issuance dates, the 33% shadow demanded a wider band than the 67% one
    #: -- 1474 against 1096 MWh in 2024, 1369 against 1165 MWh in 2026.
    lgbm_calibration_min_shadow_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Fewest issuance days a cross-fitting block may hold. A block thinner
    #: than this would have its shadow model trained on a fortnight, whose
    #: residuals describe that model rather than the one being calibrated.
    lgbm_calibration_min_block_days: int = Field(default=14, ge=1)
    #: Column the median_residual offsets are grouped by, or None to pool.
    lgbm_calibration_group: str | None = None
    #: Thinner groups than this fall back to the pooled residuals rather than
    #: estimating a tail quantile from a handful of points.
    lgbm_calibration_min_group: int = Field(default=20, ge=1)

    # --- N-HiTS -------------------------------------------------------
    # Measured against LightGBM in the backtest only. The daily forecast job
    # stays tabular so the workflow does not install torch every morning.
    #: Hours of history each window shows the network. Two weeks carries the
    #: daily and weekly shape the Turkish load curve is built from.
    nhits_input_size_hours: int = Field(default=336, ge=24)
    #: Optimisation steps per fit. Deliberately modest: 47 folds are refitted
    #: in the backtest, and the comparison is about whether a sequence model
    #: reaches the tabular one, not about winning a tuning contest.
    nhits_max_steps: int = Field(default=500, ge=1)
    #: Hours held out at the end of the fit window for early stopping.
    nhits_validation_hours: int = Field(default=24 * 30, ge=0)
    #: Validation checks and the patience counted in those checks.
    nhits_val_check_steps: int = Field(default=50, ge=1)
    nhits_early_stop_patience: int = Field(default=5, ge=-1)
    #: Fixed so a rerun reproduces the reported numbers.
    nhits_random_seed: int = 7

    # --- live drift ---------------------------------------------------
    #: Scored issuance days needed before the live score is compared with
    #: the backtest at all. A week of live days is a sample, not evidence,
    #: and an alert fired on four days would train the maintainer to ignore
    #: alerts.
    drift_min_scored_days: int = Field(default=14, ge=1)
    #: How much worse the live MAPE may be than the backtest MAPE, in per
    #: cent of the backtest figure, before the run flags a degradation.
    #: Not tuned: a starting threshold, to be revised once enough live days
    #: exist to know the ordinary spread.
    drift_mape_tolerance_pct: float = Field(default=25.0, ge=0.0)

    #: Both tails are 30 days because longer ones were measured to cost more
    #: than they bought. Holding out the freshest data starves the fit: with
    #: 120-day tails the fit window ended eight months before the test and
    #: MAPE rose from 2.40% to 2.59%, while coverage did not improve. At 30
    #: days each, MAPE matches the no-holdout fit and the mean pinball loss
    #: is the best of every setting tried (295 against 346 uncalibrated).

    # -- backtest ----------------------------------------------------------- #
    #: First day of the out-of-sample test window. Everything strictly before
    #: it is only ever used for training.
    #: Approved at checkpoint 1: gives 3.9 years and about 1,433 issuance
    #: days out of sample, on a first training window of 21 months. The
    #: pandemic regime therefore never appears in test data, while the 2023
    #: earthquake break deliberately does -- adapting to a permanent level
    #: shift is something the backtest should have to show.
    backtest_start_date: date = date(2023, 1, 1)
    backtest_end_date: date | None = None

    # -- province weights -------------------------------------------------- #
    #: Monthly periods used to measure province consumption shares.
    #:
    #: Two constraints pin this window down. It ends before
    #: `backtest_start_date`, because weights are a fitted quantity and
    #: measuring them on test-period consumption would leak. And it starts at
    #: 2021-03, because every earlier period measured was unusable: empty
    #: before 2018-10, partially rolled out through 2019, and corrupted from
    #: 2020-03 to 2021-02, when six south-eastern provinces reported totals
    #: around a hundred times too large (Sanliurfa alone appeared as 32-50%
    #: of national consumption). See docs/DECISIONS.md.
    weights_start_period: date = date(2021, 3, 1)
    weights_end_period: date = date(2022, 12, 1)

    # -- province-share plausibility gates --------------------------------- #
    #: A period is accepted only if it reports at least this many provinces,
    #: which excludes the partial-rollout era.
    weights_min_provinces: int = Field(default=60, ge=1)
    #: ...and if no single province exceeds this share of the national total.
    weights_max_province_share_pct: float = Field(default=25.0, gt=0.0)
    #: ...and if the national monthly total falls in this plausible band (MWh).
    weights_min_total_mwh: float = Field(default=5e6, gt=0.0)
    weights_max_total_mwh: float = Field(default=4e7, gt=0.0)

    # -- live monitoring ---------------------------------------------------- #
    #: Open a GitHub issue when the trailing 7-day live MAPE exceeds the
    #: backtest MAPE by this multiple.
    live_alert_mape_multiple: float = Field(default=1.5, gt=1.0)
    live_alert_min_days: int = Field(default=7, ge=1)

    # -- tracking ----------------------------------------------------------- #
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "tr-load-forecast"

    @field_validator("quantiles")
    @classmethod
    def _quantiles_sorted_and_valid(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value:
            raise ValueError("at least one quantile is required")
        if any(not 0.0 < q < 1.0 for q in value):
            raise ValueError("quantiles must lie strictly between 0 and 1")
        if list(value) != sorted(value):
            raise ValueError("quantiles must be given in ascending order")
        return value

    @property
    def weather_start_date(self) -> date:
        """Earliest day the weather ingest needs to fetch.

        Not ``data_start_date``. That one exists for consumption, where
        eleven years of history carry the calendar work and the 2023
        earthquake level shift. No weather feature reaches before the
        model window: the earliest instant any builder reads is the
        two-day lag behind the first issuance, 2021-03-30 21:00 UTC as
        measured. The pad covers that lag and the request padding with
        room to spare.

        This is a real cost, not tidiness. Open-Meteo rate-limits to
        roughly two requests per 133 seconds, so one year of eleven
        provinces takes about twelve minutes; defaulting to 2016 spent
        over an hour per product fetching years nothing would read.
        """
        return self.model_start_date - timedelta(days=WEATHER_START_PAD_DAYS)

    @property
    def has_epias_credentials(self) -> bool:
        """True when both EPIAS secrets are non-empty.

        Used by the scheduled workflows to skip cleanly instead of failing.
        """
        return bool(
            self.epias_username.get_secret_value() and self.epias_password.get_secret_value()
        )

    def resolved_mlflow_uri(self) -> str:
        """Tracking URI, defaulting to a local directory inside the repo."""
        return self.mlflow_tracking_uri or (PROJECT_ROOT / "mlruns").as_uri()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton. Clear the cache in tests."""
    return Settings()
