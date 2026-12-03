"""Central configuration for the whole project.

Every tunable lives here so that a reviewer can audit the forecasting setup --
especially the leakage-critical issuance time and data cutoff -- in one place.
Values may be overridden through the environment or a local ``.env`` file.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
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
#: hard-coded: they are derived from the EPIAS percentage-consumption-info
#: service at ingestion time (see docs/DECISIONS.md).
PROVINCES: tuple[Province, ...] = (
    Province("Istanbul", 41.0082, 28.9784, ("Istanbul-Asia", "Istanbul-Europe", "Istanbul")),
    Province("Ankara", 39.9334, 32.8597, ("Ankara",)),
    Province("Izmir", 38.4237, 27.1428, ("Izmir",)),
    Province("Bursa", 40.1826, 29.0665, ("Bursa",)),
    Province("Antalya", 36.8969, 30.7133, ("Antalya",)),
    Province("Konya", 37.8746, 32.4932, ("Konya",)),
    Province("Adana", 37.0000, 35.3213, ("Adana",)),
    Province("Kocaeli", 40.7654, 29.9408, ("Kocaeli",)),
    Province("Gaziantep", 37.0662, 37.3833, ("Gaziantep",)),
    Province("Mersin", 36.8121, 34.6415, ("Mersin", "Icel")),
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

    # -- backtest ----------------------------------------------------------- #
    #: First day of the out-of-sample test window. Everything strictly before
    #: it is only ever used for training.
    backtest_start_date: date = date(2023, 1, 1)
    backtest_end_date: date | None = None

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
