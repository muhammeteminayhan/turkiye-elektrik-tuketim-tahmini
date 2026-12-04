"""Tests for filling the README's marked blocks from the report files.

The rule this module enforces is that no figure in the documentation is
typed by hand, so the tests are about the mechanism: the markers are found,
only what sits between them changes, and a missing report produces an honest
placeholder rather than a blank or a stale number.
"""

from __future__ import annotations

import json

import pytest

from loadforecast.reporting import readme


def _backtest() -> dict[str, object]:
    return {
        "window": {
            "first_issue_date": "2023-01-01",
            "last_issue_date": "2026-12-02",
            "issuance_days": 1410,
            "quantiles": [0.1, 0.5, 0.9],
        },
        "official_benchmark": {"mape_pct": 3.007},
        "models": {
            "lightgbm_quantile": {
                "scores": {
                    "mape_pct": 2.441,
                    "mae_mwh": 972.0,
                    "coverage_pct": 80.5,
                    "mean_pinball_mwh": 330.2,
                },
                "vs_official": {"mape_skill_pct": 18.8},
            }
        },
        "imbalance_cost": [
            {
                "forecast": "lightgbm_quantile",
                "basis": "simplified: sum |error MWh| x |PTF - SMF|",
                "total_cost_try": 15543796726.6,
                "cost_per_mwh_error_try": 484.6,
                "excess_over_best_pct": 0.0,
            },
            {
                "forecast": "official_mwh",
                "basis": "simplified: sum |error MWh| x |PTF - SMF|",
                "total_cost_try": 19417144501.0,
                "cost_per_mwh_error_try": 491.9,
                "excess_over_best_pct": 24.9,
            },
        ],
    }


class TestReplaceBlock:
    def test_only_the_marked_region_changes(self) -> None:
        text = (
            "giris metni\n"
            f"{readme.BACKTEST_MARKERS[0]}\neski\n{readme.BACKTEST_MARKERS[1]}\n"
            "kapanis metni\n"
        )
        result = readme.replace_block(text, readme.BACKTEST_MARKERS, "yeni")
        assert "giris metni" in result
        assert "kapanis metni" in result
        assert "eski" not in result
        assert "yeni" in result

    def test_the_markers_survive_so_the_next_run_finds_them(self) -> None:
        start, end = readme.BACKTEST_MARKERS
        text = f"{start}\neski\n{end}\n"
        once = readme.replace_block(text, readme.BACKTEST_MARKERS, "bir")
        twice = readme.replace_block(once, readme.BACKTEST_MARKERS, "iki")
        assert twice.count(start) == 1
        assert twice.count(end) == 1
        assert "bir" not in twice

    def test_a_readme_without_the_markers_is_refused(self) -> None:
        with pytest.raises(readme.MarkerError, match="BACKTEST_START"):
            readme.replace_block("hicbir isaret yok", readme.BACKTEST_MARKERS, "x")

    def test_only_the_first_pair_is_filled(self) -> None:
        start, end = readme.LIVE_MARKERS
        text = f"{start}\na\n{end}\nara\n{start}\nb\n{end}\n"
        result = readme.replace_block(text, readme.LIVE_MARKERS, "yeni")
        assert result.count("yeni") == 1
        assert "b" in result


class TestBacktestBlock:
    def test_the_measured_numbers_reach_the_table(self) -> None:
        body = readme.backtest_block(_backtest())
        assert "2,441" in body
        assert "80,5" in body
        assert "3,007" in body
        assert "18,8" in body

    def test_turkish_decimal_commas_not_points(self) -> None:
        body = readme.backtest_block(_backtest())
        assert "2.441" not in body

    def test_the_cost_basis_travels_with_the_cost(self) -> None:
        """A simplified figure must not appear without the word simplified.

        The report states its basis in English; the README is Turkish, so the
        caveat is glossed in the renderer. What is pinned here is that the
        caveat reaches the reader, not which language it reached them in.
        """
        body = readme.backtest_block(_backtest())
        assert "Basitleştirilmiş" in body
        assert "KÜPST" in body
        assert "backtest_summary.json" in body

    def test_the_cost_rows_are_rendered_from_the_list(self) -> None:
        """The report stores a list of rows, not a dict keyed by model.

        Written against the wrong shape this block rendered nothing and said
        nothing, which is the quiet way a report loses a whole section. The
        first draft of the renderer had exactly that bug.
        """
        body = readme.backtest_block(_backtest())
        assert "15.543.796.727" in body
        assert "484,6" in body
        assert "24,9" in body

    def test_a_missing_report_says_so_rather_than_inventing(self) -> None:
        body = readme.backtest_block(None)
        assert "üretilmedi" in body
        assert "%" not in body


class TestSignedPercent:
    """The sign belongs outside the per-cent mark: -%72,0, not %-72,0."""

    def test_a_negative_skill_reads_correctly(self) -> None:
        assert readme._signed(-72.0) == "-%72,0"

    def test_a_positive_skill_carries_a_plus(self) -> None:
        assert readme._signed(18.8) == "+%18,8"

    def test_zero_carries_no_sign(self) -> None:
        assert readme._signed(0.0) == "%0,0"

    def test_a_missing_figure_is_a_dash_not_a_zero(self) -> None:
        assert readme._signed(None) == "—"


class TestLiveBlock:
    def test_an_unscored_run_reports_its_state(self) -> None:
        body = readme.live_block(
            {
                "status": "published, but no outcome has arrived yet",
                "published_hours": 24,
                "awaiting_outcome_hours": 24,
            }
        )
        assert "24" in body
        assert "MAPE" not in body

    def test_a_scored_run_shows_the_waiting_hours_too(self) -> None:
        """The unresolved hours belong beside the score, not out of sight."""
        body = readme.live_block(
            {
                "status": "scored",
                "scored_hours": 240,
                "awaiting_outcome_hours": 14,
                "window": {
                    "first_issue_date": "2026-12-05",
                    "last_issue_date": "2026-12-15",
                    "issuance_days_scored": 10,
                },
                "scores": {
                    "mape_pct": 2.5,
                    "mae_mwh": 1000.0,
                    "coverage_pct": 79.0,
                    "mean_pinball_mwh": 340.0,
                },
                "vs_official": {"mape_skill_pct": 12.0},
            }
        )
        assert "2,500" in body
        assert "14 saat sonucunu bekliyor" in body

    def test_before_the_first_run_it_says_so(self) -> None:
        assert "başlamadı" in readme.live_block(None)


class TestLeakageBlock:
    def test_the_honest_variant_is_marked_as_honest(self) -> None:
        body = readme.leakage_block(
            {
                "window": {"issuance_days_shared": 2050},
                "variants": [
                    {
                        "variant": "archive",
                        "weather_source": "archive",
                        "leaky": True,
                        "mape_pct": 2.461,
                        "mape_advantage_pct_of_honest": 2.0,
                    },
                    {
                        "variant": "forecast",
                        "weather_source": "forecast",
                        "leaky": False,
                        "mape_pct": 2.511,
                        "mape_advantage_pct_of_honest": 0.0,
                    },
                ],
            }
        )
        assert "2050" in body
        assert "**evet**" in body  # the honest row is the emphasised one
        assert "2,461" in body and "2,511" in body


class TestRender:
    def test_blocks_the_readme_does_not_declare_are_skipped(self, tmp_path) -> None:
        start, end = readme.BACKTEST_MARKERS
        path = tmp_path / "README.md"
        path.write_text(f"# Baslik\n\n{start}\n{end}\n", encoding="utf-8")
        (tmp_path / "backtest_summary.json").write_text(json.dumps(_backtest()), encoding="utf-8")
        result = readme.render(path.read_text(encoding="utf-8"), reports_root=tmp_path)
        assert "2,441" in result
        # No live or leakage markers present, and that is not an error.
        assert readme.LIVE_MARKERS[0] not in result

    def test_run_rewrites_the_file_in_place(self, tmp_path) -> None:
        start, end = readme.BACKTEST_MARKERS
        path = tmp_path / "README.md"
        path.write_text(f"ustte\n{start}\neski\n{end}\naltta\n", encoding="utf-8")
        (tmp_path / "backtest_summary.json").write_text(json.dumps(_backtest()), encoding="utf-8")
        readme.run(path=path, reports_root=tmp_path)
        written = path.read_text(encoding="utf-8")
        assert "ustte" in written and "altta" in written
        assert "eski" not in written

    def test_a_missing_readme_is_refused(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="no README"):
            readme.run(path=tmp_path / "absent.md", reports_root=tmp_path)


class TestComparisonBlock:
    """The N-HiTS head-to-head block.

    Its window is shorter than the headline backtest's and it is scored on a
    restricted set of hours, so the figures legitimately disagree with
    section 7's. The block must print its own window for that reason -- a
    reader comparing the two tables without it would think one of them wrong.
    """

    @staticmethod
    def _report() -> dict[str, object]:
        return {
            "window": {
                "first_issue_date": "2025-01-01",
                "last_issue_date": "2026-12-02",
                "issuance_days": 701,
            },
            "models": {
                "lightgbm_quantile": {
                    "scores": {
                        "mape_pct": 2.2846,
                        "mae_mwh": 917.35,
                        "coverage_pct": 83.888,
                        "interval_width_mwh": 3930.01,
                        "mean_pinball_mwh": 318.417,
                    },
                    "vs_official": {"mape_skill_pct": 20.2377},
                },
                "nhits_quantile": {
                    "scores": {
                        "mape_pct": 3.0151,
                        "mae_mwh": 1183.99,
                        "coverage_pct": 43.6,
                        "interval_width_mwh": 1426.28,
                        "mean_pinball_mwh": 463.75,
                    },
                    "vs_official": {"mape_skill_pct": -5.2435},
                },
            },
        }

    def test_the_window_is_printed_beside_the_table(self) -> None:
        body = readme.comparison_block(self._report())
        assert "2025-01-01" in body
        assert "2026-12-02" in body
        assert "701" in body

    def test_the_losing_model_keeps_its_negative_skill(self) -> None:
        """A sign dropped here would turn a loss against the official plan
        into a win, which is the one thing this table exists to report."""
        body = readme.comparison_block(self._report())
        assert "-%5,2" in body

    def test_the_interval_width_is_shown(self) -> None:
        """Undercoverage is only legible next to the width that caused it."""
        body = readme.comparison_block(self._report())
        assert "1426" in body
        assert "%43,6" in body

    def test_a_missing_report_says_so_instead_of_rendering_an_empty_table(self) -> None:
        assert "koşulmadı" in readme.comparison_block(None)

    def test_the_block_is_wired_into_render(self, tmp_path) -> None:
        """A block function nobody calls is the quiet way a section dies.

        Rendered against an empty reports folder, so the assertion is about
        the wiring and not about whatever the real reports happen to say.
        """
        start, end = readme.COMPARISON_MARKERS
        nl = chr(10)
        text = "x" + nl + start + nl + "old" + nl + end + nl + "y"
        rendered = readme.render(text, reports_root=tmp_path)
        assert "old" not in rendered
        assert "koşulmadı" in rendered


class TestLiveStatusWording:
    """The live report's status is English; the README is Turkish.

    A reader who cannot read the status cannot read the section, so the
    wording is mapped here. An unmapped status must still reach the page:
    swallowing it would turn an unexpected state into an empty line.
    """

    def test_the_waiting_status_is_turkish(self) -> None:
        body = readme.live_block(
            {
                "status": "published, but no outcome has arrived yet",
                "published_hours": 24,
                "awaiting_outcome_hours": 24,
            }
        )
        assert "sonucu henüz gelmedi" in body
        assert "published" not in body

    def test_the_empty_status_is_turkish(self) -> None:
        body = readme.live_block({"status": "no forecasts published yet", "published_hours": 0})
        assert "Henüz yayımlanmış tahmin yok" in body

    def test_an_unmapped_status_still_reaches_the_reader(self) -> None:
        body = readme.live_block({"status": "something new", "published_hours": 3})
        assert "something new" in body

    def test_the_hours_awaiting_an_outcome_are_always_shown(self) -> None:
        """A score that hid them would improve whenever publishing failed."""
        body = readme.live_block(
            {
                "status": "published, but no outcome has arrived yet",
                "published_hours": 48,
                "awaiting_outcome_hours": 24,
            }
        )
        assert "48" in body
        assert "24" in body


class TestWindowsAreAlwaysPrinted:
    """Three blocks quote a MAPE over three different windows.

    The leakage experiment is rerun less often than the backtest, and the
    N-HiTS comparison covers a shorter span, so their figures legitimately
    disagree with the headline. Without each window on the page that reads
    as one of them being wrong.
    """

    def test_every_block_that_quotes_a_mape_names_its_window(self) -> None:
        leakage = {
            "window": {
                "issuance_days_shared": 2050,
                "first_issue_date": "2021-04-01",
                "last_issue_date": "2026-12-02",
            },
            "variants": [
                {
                    "variant": "forecast",
                    "weather_source": "forecast",
                    "leaky": False,
                    "mape_pct": 2.511,
                    "mape_advantage_pct_of_honest": 0.0,
                }
            ],
        }
        body = readme.leakage_block(leakage)
        assert "2021-04-01" in body
        assert "2026-12-02" in body
        assert "2050" in body
