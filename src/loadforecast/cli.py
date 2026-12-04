"""Command line entry points.

One command per thing the project does, so the GitHub workflows contain shell
lines rather than inline Python. Every command is a thin wrapper: the logic
lives in the module it calls, which is also what the tests exercise. A CLI
that grew its own behaviour would be a second implementation to keep honest.

Credentials are never arguments. They are read from the environment through
Settings, so nothing secret can end up in a shell history, a workflow log or
a process listing.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Annotated

import typer

from loadforecast.config import ISTANBUL, PATHS, get_settings

app = typer.Typer(
    help="Day-ahead probabilistic forecasting of Turkish electricity consumption.",
    no_args_is_help=True,
    add_completion=False,
)
ingest_app = typer.Typer(help="Fetch and store source data.", no_args_is_help=True)
report_app = typer.Typer(help="Write the report files the README quotes.", no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")
app.add_typer(report_app, name="report")

logger = logging.getLogger("loadforecast")

DateOption = Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"])]


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    _configure_logging(verbose)
    PATHS.ensure()


def _as_date(value: datetime | None, default: date) -> date:
    return value.date() if value is not None else default


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #


@ingest_app.command("epias")
def ingest_epias(
    series: Annotated[
        list[str] | None, typer.Argument(help="Series names; all when omitted.")
    ] = None,
    start: DateOption = None,
    end: DateOption = None,
) -> None:
    """Fetch EPIAS series incrementally into the raw store."""
    from loadforecast.ingest.epias import SERIES, ingest_series

    settings = get_settings()
    names = series or sorted(SERIES)
    first = _as_date(start, settings.data_start_date)
    last = _as_date(end, datetime.now(ISTANBUL).date())
    for name in names:
        result = ingest_series(name, first, last)
        typer.echo(f"{name}: {result}")


@ingest_app.command("weather")
def ingest_weather_command(
    sources: Annotated[list[str] | None, typer.Argument(help="Products; all when omitted.")] = None,
    start: DateOption = None,
    end: DateOption = None,
) -> None:
    """Fetch Open-Meteo products for every configured province."""
    from loadforecast.ingest.weather import SOURCES, ingest_weather

    settings = get_settings()
    names = sources or sorted(SOURCES)
    # weather_start_date, not data_start_date: no weather feature reaches
    # before the model window, and at twelve rate-limited minutes a year
    # the difference is over an hour per product. --start still overrides.
    first = _as_date(start, settings.weather_start_date)
    last = _as_date(end, datetime.now(ISTANBUL).date() + timedelta(days=2))
    for name in names:
        typer.echo(f"{name}: {ingest_weather(name, first, last)}")


@ingest_app.command("weights")
def ingest_weights_command() -> None:
    """Measure province consumption weights and store them."""
    from loadforecast.ingest.weights import ingest_weights

    typer.echo(f"weights: {ingest_weights()}")


# --------------------------------------------------------------------------- #
# forecast and evaluation
# --------------------------------------------------------------------------- #


@app.command("build-features")
def build_features_command(
    end: DateOption = None,
) -> None:
    """Rebuild the feature matrix from the stored raw data.

    Needed before forecasting or retraining on a fresh checkout, and after
    every ingest: the matrix is derived, so it is not committed.
    """
    from loadforecast.features.store import rebuild

    summary = rebuild(end=end.date() if end is not None else None)
    typer.echo(
        f"wrote {summary['path']}: {summary['rows']} rows, "
        f"{summary['issuances_served']} of {summary['issuances_requested']} issuances, "
        f"{summary['issuances_skipped']} skipped"
    )


@app.command()
def forecast(
    issue_date: DateOption = None,
    force: Annotated[bool, typer.Option(help="Overwrite an existing file.")] = False,
) -> None:
    """Publish the day-ahead forecast issued on a given morning."""
    from loadforecast.live.forecast import forecast_path, run

    day = _as_date(issue_date, datetime.now(ISTANBUL).date())
    existing = forecast_path(day)
    if existing.exists() and not force:
        typer.echo(f"{existing} already exists; pass --force to replace it")
        raise typer.Exit(code=0)
    typer.echo(f"wrote {run(issue_date=day)}")


@app.command("evaluate-live")
def evaluate_live() -> None:
    """Score every published forecast whose outcome has arrived."""
    from loadforecast.live.evaluate import run

    path = run()
    typer.echo(f"wrote {path}")


@app.command("check-drift")
def check_drift(
    fail: Annotated[
        bool, typer.Option("--fail", help="Exit non-zero when the live score has slipped.")
    ] = False,
) -> None:
    """Compare the live score with the backtest and record the verdict.

    Exits zero by default even when degraded, so a slipping model does not
    read as a broken pipeline in the workflow log. The caller decides what
    to do with the verdict; --fail is for a job that should stop.
    """
    from loadforecast.live.drift import STATUS_DEGRADED, run

    verdict = run()
    typer.echo(f"{verdict['status']}: {verdict.get('detail', '')}")
    if fail and verdict["status"] == STATUS_DEGRADED:
        raise typer.Exit(code=1)


@app.command()
def retrain(
    issue_date: DateOption = None,
) -> None:
    """Fit on everything publishable as of a date and report the fit.

    Separate from ``forecast`` because the two answer different questions.
    This one says what the model looks like today -- which features it leans
    on, how many rounds it needed, how wide the calibration made the band --
    without publishing a claim about tomorrow.
    """
    import json

    from loadforecast.backtest.walkforward import trainable_rows
    from loadforecast.features.store import load as load_matrix
    from loadforecast.models.lgbm import LightGBMQuantile

    settings = get_settings()
    day = _as_date(issue_date, datetime.now(ISTANBUL).date())
    matrix = load_matrix()
    train = trainable_rows(matrix, day, settings)
    model = LightGBMQuantile(settings)
    model.fit(train, settings.quantiles)

    summary = {
        "issue_date": day.isoformat(),
        "train_rows": len(train),
        "train_days": int(train["issue_date"].nunique()),
        **model.detail(),
        "calibration": model.calibration_summary(),
        "top_features": model.importance().head(15).to_dict(orient="records"),
    }
    path = PATHS.reports / "model_card.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #


@app.command("backtest")
def backtest(
    start: str | None = typer.Option(None, help="First issuance day, ISO. Default: configured."),
    end: str | None = typer.Option(None, help="Last issuance day, ISO. Default: last stored."),
    compare_nhits: bool = typer.Option(
        False,
        "--compare-nhits",
        help="Run LightGBM against N-HiTS instead, writing a separate report.",
    ),
) -> None:
    """Walk the models over the test window and write the summary report.

    This is the command behind every backtest figure in the README. It is slow
    by nature -- each fold refits -- and it is not part of the daily workflow.
    """
    from loadforecast.backtest import runner

    first = date.fromisoformat(start) if start else None
    last = date.fromisoformat(end) if end else None
    if compare_nhits:
        predictions, report = runner.run(
            runner.COMPARISON_MODELS,
            start=first,
            end=last,
            filename=runner.COMPARISON_FILENAME,
            report_filename="headtohead_summary.json",
            shared_only=True,
        )
    else:
        predictions, report = runner.run(start=first, end=last)
    typer.echo(f"wrote {predictions}")
    typer.echo(f"wrote {report}")


@report_app.command("quality")
def report_quality() -> None:
    """Measure the stored source data."""
    from loadforecast.ingest.quality import build_report, write_report

    typer.echo(f"wrote {write_report(build_report())}")


@report_app.command("features")
def report_features() -> None:
    """Measure the feature matrix."""
    from loadforecast.reporting.features import run

    typer.echo(f"wrote {run()}")


@report_app.command("leakage")
def report_leakage() -> None:
    """Run the weather leakage experiment and write its report."""
    from loadforecast.reporting.leakage import run

    typer.echo(f"wrote {run()}")


@report_app.command("readme")
def report_readme() -> None:
    """Refill the README's marked blocks from the report files.

    Nothing outside the markers is touched, so the prose stays the author's
    and the numbers stay the measurement's.
    """
    from loadforecast.reporting.readme import run

    typer.echo(f"updated {run()}")


@report_app.command("figures")
def report_figures() -> None:
    """Redraw the README figures from the stored backtest predictions."""
    import pandas as pd

    from loadforecast.reporting.plots import draw_all

    settings = get_settings()
    predictions = pd.read_parquet(PATHS.processed / "backtest_predictions.parquet")
    for path in draw_all(predictions, settings.quantiles):
        typer.echo(f"wrote {path}")


if __name__ == "__main__":  # pragma: no cover
    app()
