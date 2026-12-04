"""Fill the README's marked blocks from the report files.

The rule this module exists to enforce: no figure in the documentation is
typed by hand. Every number between the markers is read out of a JSON file
that a run produced, so a claim that stops being true stops appearing
instead of quietly ageing into a lie.

The markers are HTML comments, so they are invisible when the README is
rendered and survive editing around them. Text outside the markers is the
author's and is never touched.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from loadforecast.config import PATHS

logger = logging.getLogger(__name__)

BACKTEST_MARKERS = ("<!-- BACKTEST_START -->", "<!-- BACKTEST_END -->")
LIVE_MARKERS = ("<!-- LIVE_METRICS_START -->", "<!-- LIVE_METRICS_END -->")
LEAKAGE_MARKERS = ("<!-- LEAKAGE_START -->", "<!-- LEAKAGE_END -->")
COMPARISON_MARKERS = ("<!-- COMPARISON_START -->", "<!-- COMPARISON_END -->")

#: The live report states its status in English, like the rest of the code.
#: An unmapped status falls through with its raw text rather than being
#: hidden: a status nobody translated is still a status the reader needs.
STATUS_WORDING = {
    "no forecasts published yet": "Henüz yayımlanmış tahmin yok.",
    "published, but no outcome has arrived yet": ("Tahmin yayımlandı, sonucu henüz gelmedi."),
}

PRIMARY_MODEL = "lightgbm_quantile"
NAIVE_MODEL = "seasonal_naive"
MODEL_LABELS = {
    PRIMARY_MODEL: "LightGBM kantil",
    NAIVE_MODEL: "Mevsimsel naive",
    "nhits_quantile": "N-HiTS",
    "official_mwh": "Resmî EPİAŞ planı",
}


class MarkerError(RuntimeError):
    """The README does not carry the markers this module writes between."""


def _read(path: Path) -> dict[str, object] | None:
    if not path.exists():
        logger.warning("no %s; its block will say so", path.name)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: object, digits: int = 3, suffix: str = "") -> str:
    """Turkish decimal comma, or an em dash when the figure is absent."""
    if value is None or not isinstance(value, (int, float)):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",") + suffix


def _signed(value: object, digits: int = 1) -> str:
    """A signed percentage with the sign outside the mark: -%72,0, not %-72,0."""
    if value is None or not isinstance(value, (int, float)):
        return "—"
    sign = "+" if value > 0 else ("-" if value < 0 else "")
    return f"{sign}%{_number(abs(value), digits)}"


def backtest_block(report: dict[str, object] | None) -> str:
    """The headline table, straight out of reports/backtest_summary.json."""
    if not report:
        return "_Geriye dönük test raporu henüz üretilmedi._"
    window = report.get("window", {})
    official = report.get("official_benchmark", {}) or {}
    lines = [
        f"**Pencere:** {window.get('first_issue_date')} – {window.get('last_issue_date')} "
        f"({window.get('issuance_days')} tahmin günü, "
        f"nominal kapsama %{int((window.get('quantiles') or [0.1, 0.5, 0.9])[-1] * 100) - int((window.get('quantiles') or [0.1, 0.5, 0.9])[0] * 100)})",
        "",
        "| Model | MAPE | MAE (MWh) | Kapsama | Pinball | Resmî plana karşı |",
        "|---|---|---|---|---|---|",
    ]
    models = report.get("models", {})
    for name, section in models.items():
        scores = section.get("scores", {})
        skill = (section.get("vs_official") or {}).get("mape_skill_pct")
        lines.append(
            f"| {MODEL_LABELS.get(name, name)} "
            f"| %{_number(scores.get('mape_pct'))} "
            f"| {_number(scores.get('mae_mwh'), 0)} "
            f"| %{_number(scores.get('coverage_pct'), 1)} "
            f"| {_number(scores.get('mean_pinball_mwh'), 1)} "
            f"| {_signed(skill)} |"
        )
    if official.get("mape_pct") is not None:
        lines += [
            "",
            f"Resmî EPİAŞ planının aynı saatlerdeki MAPE'si: "
            f"**%{_number(official.get('mape_pct'))}**.",
        ]
    # A list of rows, one per forecast, each carrying its own basis string.
    # Written against a dict, this block rendered nothing and said nothing --
    # the quiet way a report loses a whole section.
    cost = report.get("imbalance_cost") or []
    if cost:
        lines += ["", "**Basitleştirilmiş dengesizlik maliyeti** (ortak saatler):", ""]
        lines += [
            "| Kaynak | Toplam (TRY) | Hata MWh'i başına | En iyiye fark |",
            "|---|---|---|---|",
        ]
        for row in cost:
            name = str(row.get("forecast", ""))
            total = f"{row.get('total_cost_try', 0):,.0f}".replace(",", ".")
            excess = row.get("excess_over_best_pct")
            lines.append(
                f"| {MODEL_LABELS.get(name, name)} | {total} "
                f"| {_number(row.get('cost_per_mwh_error_try'), 1)} "
                f"| {_signed(excess)} |"
            )
        # The report states its basis in English, like the rest of the code. A Turkish
        # reader needs the caveat in Turkish or it is not a caveat at all, so the
        # gloss lives here and points back at the report for the exact wording.
        basis = next((row.get("basis") for row in cost if row.get("basis")), None)
        if basis:
            lines += [
                "",
                "_Hesap temeli: Σ |hata MWh| × |PTF − SMF|. "
                "**Basitleştirilmiş**: yön, yasal 0,97/1,03 katsayıları, KÜPST "
                "ve portföy netleştirmesi hesaba katılmaz. Raporun kendi "
                "ifadesi `reports/backtest_summary.json` içindedir._",
            ]
    return "\n".join(lines)


def live_block(report: dict[str, object] | None) -> str:
    """What the published forecasts actually scored."""
    if not report:
        return "_Canlı koşu henüz başlamadı._"
    status = report.get("status")
    if status != "scored":
        published = report.get("published_hours", 0)
        waiting = report.get("awaiting_outcome_hours", 0)
        wording = STATUS_WORDING.get(
            str(status),
            f"beklenmeyen durum: {status}",
        )
        return f"_{wording}_ Yayımlanan saat: {published}; sonucu beklenen: {waiting}."
    window = report.get("window", {})
    scores = report.get("scores", {})
    skill = (report.get("vs_official") or {}).get("mape_skill_pct")
    lines = [
        f"**Pencere:** {window.get('first_issue_date')} – {window.get('last_issue_date')} "
        f"({window.get('issuance_days_scored')} puanlanmış gün, "
        f"{report.get('scored_hours')} saat; "
        f"{report.get('awaiting_outcome_hours', 0)} saat sonucunu bekliyor)",
        "",
        "| Ölçüt | Değer |",
        "|---|---|",
        f"| MAPE | %{_number(scores.get('mape_pct'))} |",
        f"| MAE | {_number(scores.get('mae_mwh'), 0)} MWh |",
        f"| P10–P90 kapsama | %{_number(scores.get('coverage_pct'), 1)} |",
        f"| Pinball | {_number(scores.get('mean_pinball_mwh'), 1)} |",
    ]
    if skill is not None:
        lines.append(f"| Resmî plana karşı | {_signed(skill)} |")
    return "\n".join(lines)


def leakage_block(report: dict[str, object] | None) -> str:
    """How much apparent accuracy a weather value we could not have had buys."""
    if not report:
        return "_Sızıntı deneyi henüz koşulmadı._"
    window = report.get("window", {})
    lines = [
        # The window is printed because this experiment is rerun less often than
        # the backtest, so its day count can lag section 7 by a snapshot. A
        # reader who can see both windows can tell that apart from an error.
        f"**Pencere:** {window.get('first_issue_date')} – {window.get('last_issue_date')}, "
        f"{window.get('issuance_days_shared')} ortak tahmin günü. Aynı boru hattı, aynı "
        "saatler; yalnızca hedef günün sıcaklık kaynağı değişiyor.",
        "",
        "| Varyant | Hava kaynağı | Dürüst mü | MAPE | Avantaj |",
        "|---|---|---|---|---|",
    ]
    for row in report.get("variants", []):
        advantage = row.get("mape_advantage_pct_of_honest")
        lines.append(
            f"| `{row.get('variant')}` | {row.get('weather_source')} "
            f"| {'hayır' if row.get('leaky') else '**evet**'} "
            f"| %{_number(row.get('mape_pct'))} "
            f"| {_signed(advantage)} |"
        )
    return "\n".join(lines)


def comparison_block(report: dict[str, object] | None) -> str:
    """The N-HiTS head-to-head, from reports/headtohead_summary.json.

    Scored on a shorter window than the headline backtest and only on the
    hours both models served, so the MAPE here will not match section 7's.
    The window is printed for that reason.
    """
    if not report:
        return "_Karşılaştırma henüz koşulmadı._"
    window = report.get("window", {})
    lines = [
        f"**Pencere:** {window.get('first_issue_date')} – {window.get('last_issue_date')} "
        f"({window.get('issuance_days')} gün). Yalnızca iki modelin de tahmin "
        "verdiği saatler puanlanır.",
        "",
        "| Model | MAPE | MAE (MWh) | Kapsama | Bant (MWh) | Pinball | Resmî plana karşı |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, section in (report.get("models") or {}).items():
        scores = section.get("scores", {})
        skill = (section.get("vs_official") or {}).get("mape_skill_pct")
        lines.append(
            f"| {MODEL_LABELS.get(name, name)} "
            f"| %{_number(scores.get('mape_pct'))} "
            f"| {_number(scores.get('mae_mwh'), 0)} "
            f"| %{_number(scores.get('coverage_pct'), 1)} "
            f"| {_number(scores.get('interval_width_mwh'), 0)} "
            f"| {_number(scores.get('mean_pinball_mwh'), 1)} "
            f"| {_signed(skill)} |"
        )
    return "\n".join(lines)


def replace_block(text: str, markers: tuple[str, str], body: str) -> str:
    """Swap what sits between two markers, leaving the rest untouched."""
    start, end = markers
    pattern = re.compile(
        f"{re.escape(start)}.*?{re.escape(end)}",
        re.DOTALL,
    )
    if not pattern.search(text):
        raise MarkerError(f"the README carries no {start} ... {end} pair")
    return pattern.sub(f"{start}\n{body}\n{end}", text, count=1)


def render(readme: str, reports_root: Path | None = None) -> str:
    """Fill every block the README declares, skipping those it does not."""
    folder = reports_root or PATHS.reports
    blocks = (
        (BACKTEST_MARKERS, backtest_block(_read(folder / "backtest_summary.json"))),
        (LIVE_MARKERS, live_block(_read(folder / "live_metrics.json"))),
        (LEAKAGE_MARKERS, leakage_block(_read(folder / "leakage_experiment.json"))),
        (
            COMPARISON_MARKERS,
            comparison_block(_read(folder / "headtohead_summary.json")),
        ),
    )
    for markers, body in blocks:
        try:
            readme = replace_block(readme, markers, body)
        except MarkerError as error:
            logger.info("%s", error)
    return readme


def run(path: Path | None = None, reports_root: Path | None = None) -> Path:
    """Rewrite the README in place and return where it is."""
    target = path or (PATHS.root / "README.md")
    if not target.exists():
        raise FileNotFoundError(f"no README at {target}")
    original = target.read_text(encoding="utf-8")
    updated = render(original, reports_root)
    if updated != original:
        target.write_text(updated, encoding="utf-8")
    return target


__all__ = [
    "BACKTEST_MARKERS",
    "COMPARISON_MARKERS",
    "LEAKAGE_MARKERS",
    "LIVE_MARKERS",
    "MarkerError",
    "backtest_block",
    "comparison_block",
    "leakage_block",
    "live_block",
    "render",
    "replace_block",
    "run",
]
