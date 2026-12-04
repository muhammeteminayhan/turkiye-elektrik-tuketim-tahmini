"""Tests for the command line.

The CLI is a thin wrapper, so these tests check the wrapping: that a command
exists, that it parses dates the way the workflows will pass them, that it
refuses to overwrite a published claim by accident, and that no command
offers to take a credential on the command line.
"""

from __future__ import annotations

import datetime as dt

from typer.testing import CliRunner

from loadforecast import cli

runner = CliRunner()


class TestSurface:
    def test_the_top_level_lists_every_documented_command(self) -> None:
        result = runner.invoke(cli.app, ["--help"])
        assert result.exit_code == 0
        for name in ("forecast", "evaluate-live", "retrain", "ingest", "report"):
            assert name in result.output

    def test_ingest_has_a_command_per_source(self) -> None:
        result = runner.invoke(cli.app, ["ingest", "--help"])
        assert result.exit_code == 0
        for name in ("epias", "weather", "weights"):
            assert name in result.output

    def test_report_has_a_command_per_report_file(self) -> None:
        result = runner.invoke(cli.app, ["report", "--help"])
        assert result.exit_code == 0
        for name in ("quality", "features", "leakage", "figures"):
            assert name in result.output

    def test_no_command_accepts_a_credential(self) -> None:
        """Secrets come from the environment, never from a command line.

        A password passed as an option lands in shell history, in a CI log
        and in the process list. Settings reads them from the environment, so
        there is nothing here to pass -- and this test is what keeps it that
        way when a later command is tempted to add a convenience flag.
        """
        banned = ("--password", "--username", "--secret", "--token", "--api-key")
        groups = ([], ["ingest"], ["report"])
        seen: list[str] = []
        for group in groups:
            listing = runner.invoke(cli.app, [*group, "--help"]).output
            for line in listing.splitlines():
                name = line.strip().lstrip("|").strip().split()[0:1]
                if name:
                    seen.append(name[0])
        for command in seen:
            if command.startswith("-") or not command.isalpha():
                continue
            text = runner.invoke(cli.app, [command, "--help"]).output
            assert not any(flag in text for flag in banned), command


class TestForecastCommand:
    def test_an_existing_file_is_not_overwritten_silently(self, tmp_path, monkeypatch) -> None:
        day = dt.date(2026, 1, 2)
        existing = tmp_path / f"{day.isoformat()}.csv"
        existing.write_text("already published\n", encoding="utf-8")
        import loadforecast.live.forecast as live

        monkeypatch.setattr(live, "forecast_path", lambda d, root=None: tmp_path / f"{d}.csv")
        called: list[object] = []
        monkeypatch.setattr(live, "run", lambda **kwargs: called.append(kwargs))

        result = runner.invoke(cli.app, ["forecast", "--issue-date", day.isoformat()])
        assert result.exit_code == 0
        assert "already exists" in result.output
        assert not called, "it must not republish over an existing claim"
        assert existing.read_text(encoding="utf-8") == "already published\n"

    def test_force_republishes(self, tmp_path, monkeypatch) -> None:
        day = dt.date(2026, 1, 2)
        (tmp_path / f"{day.isoformat()}.csv").write_text("old\n", encoding="utf-8")
        import loadforecast.live.forecast as live

        monkeypatch.setattr(live, "forecast_path", lambda d, root=None: tmp_path / f"{d}.csv")
        called: list[object] = []

        def fake_run(**kwargs):
            called.append(kwargs)
            return tmp_path / "written.csv"

        monkeypatch.setattr(live, "run", fake_run)
        result = runner.invoke(cli.app, ["forecast", "--issue-date", day.isoformat(), "--force"])
        assert result.exit_code == 0
        assert called and called[0]["issue_date"] == day

    def test_the_date_is_parsed_as_an_iso_day(self, tmp_path, monkeypatch) -> None:
        import loadforecast.live.forecast as live

        monkeypatch.setattr(live, "forecast_path", lambda d, root=None: tmp_path / f"{d}.csv")
        seen: list[dt.date] = []
        monkeypatch.setattr(
            live, "run", lambda **kwargs: seen.append(kwargs["issue_date"]) or tmp_path / "x"
        )
        runner.invoke(cli.app, ["forecast", "--issue-date", "2026-03-09"])
        assert seen == [dt.date(2026, 3, 9)]

    def test_a_malformed_date_is_rejected(self) -> None:
        result = runner.invoke(cli.app, ["forecast", "--issue-date", "09/03/2026"])
        assert result.exit_code != 0


class TestEvaluateLive:
    def test_it_writes_and_says_where(self, tmp_path, monkeypatch) -> None:
        import loadforecast.live.evaluate as live

        monkeypatch.setattr(live, "run", lambda: tmp_path / "live_metrics.json")
        result = runner.invoke(cli.app, ["evaluate-live"])
        assert result.exit_code == 0
        assert "live_metrics.json" in result.output
