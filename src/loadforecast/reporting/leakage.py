"""Write the weather leakage experiment to the file the README quotes.

The experiment's result is a number that is uncomfortable to publish: how
much apparent accuracy a pipeline gains by reading a weather value it could
not have had. Keeping it in a report file rather than in prose means the
figure in the documentation is whatever the last run produced, including on
the day it moves in the wrong direction.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from loadforecast.backtest.leakage_experiment import run_experiment
from loadforecast.config import PATHS, Settings, get_settings
from loadforecast.features.build import FeatureInputs

REPORT_FILENAME = "leakage_experiment.json"


def measure(
    quantiles: Sequence[float] | None = None,
    settings: Settings | None = None,
    end: date | None = None,
    inputs: FeatureInputs | None = None,
) -> dict[str, object]:
    """Run the experiment and stamp it."""
    settings = settings or get_settings()
    report = {"generated_at": datetime.now(UTC).isoformat()}
    report.update(run_experiment(quantiles=quantiles, settings=settings, end=end, inputs=inputs))
    return report


def write_report(report: dict[str, object], root: Path | None = None) -> Path:
    target = (root or PATHS.reports) / REPORT_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def run(
    root: Path | None = None,
    settings: Settings | None = None,
    end: date | None = None,
) -> Path:
    """Measure and write, the entry point the CLI and the workflow call."""
    return write_report(measure(settings=settings, end=end), root=root)


__all__ = ["REPORT_FILENAME", "measure", "run", "write_report"]
