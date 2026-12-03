"""Report rendering: CSV plus a self-contained HTML summary.

No external assets or network calls, so a report can be emailed or archived and
still render. Everything is explicitly labelled as a historical out-of-sample
estimate — the reports must never imply a guarantee.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from bot.validation.pipeline import ValidationReport

DISCLAIMER = (
    "Historical out-of-sample estimate. Not a guarantee, not investment advice, "
    "and not evidence that this strategy will be profitable in future. "
    "Past performance does not predict future results."
)

_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem auto;
max-width:1000px;color:#1a1a1a;line-height:1.5;padding:0 1rem}
h1{font-size:1.5rem;margin-bottom:.25rem}
h2{font-size:1.1rem;margin-top:2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}
table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.9rem}
th,td{padding:.4rem .6rem;border-bottom:1px solid #eee;text-align:left}
th{background:#fafafa;font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.pass{color:#0a7d28;font-weight:600}
.fail{color:#b3261e;font-weight:600}
.warn{color:#8a6d00;font-weight:600}
.muted{color:#666;font-size:.85rem}
.disclaimer{margin-top:2rem;padding:1rem;background:#fff8e1;
border-left:4px solid #f0b400;font-size:.9rem}
.meta{color:#555;font-size:.9rem}
""".strip()


def _fmt(value: float, digits: int = 2, suffix: str = "") -> str:
    if value is None or not isinstance(value, (int, float)):
        return "-"
    if value != value:  # NaN
        return "-"
    if value == float("inf"):
        return "inf"
    return f"{value:,.{digits}f}{suffix}"


def _rows_table(rows: list[tuple[str, str]]) -> str:
    body = "".join(
        f"<tr><th>{html.escape(label)}</th><td class='num'>{html.escape(value)}</td></tr>"
        for label, value in rows
        if label or value
    )
    return f"<table>{body}</table>"


def _folds_table(report: ValidationReport) -> str:
    if not report.oos.folds:
        return "<p class='muted'>No walk-forward folds were completed.</p>"
    header = (
        "<tr><th>#</th><th>Train end</th><th>Test start</th><th>Test end</th>"
        "<th>Chosen config</th><th class='num'>Test trades</th>"
        "<th class='num'>Test exp (R)</th></tr>"
    )
    body = []
    for fold in report.oos.folds:
        chosen = html.escape(fold.chosen or "—")
        body.append(
            "<tr>"
            f"<td>{fold.index}</td>"
            f"<td>{pd.to_datetime(fold.train_end_ts, unit='ms', utc=True):%Y-%m-%d}</td>"
            f"<td>{pd.to_datetime(fold.test_start_ts, unit='ms', utc=True):%Y-%m-%d}</td>"
            f"<td>{pd.to_datetime(fold.test_end_ts, unit='ms', utc=True):%Y-%m-%d}</td>"
            f"<td class='muted'>{chosen}</td>"
            f"<td class='num'>{fold.test_trades}</td>"
            f"<td class='num'>{fold.test_expectancy_r:+.3f}</td>"
            "</tr>"
        )
    return f"<table>{header}{''.join(body)}</table>"


def _regimes_table(report: ValidationReport) -> str:
    rows = report.regimes.as_rows()
    if not rows:
        return "<p class='muted'>No out-of-sample trades to split by regime.</p>"
    header = (
        "<tr><th>Regime</th><th class='num'>Trades</th><th class='num'>Win rate</th>"
        "<th class='num'>Expectancy (R)</th><th class='num'>Profit factor</th>"
        "<th class='num'>Total R</th></tr>"
    )
    body = []
    for row in rows:
        win = f"{row['win_rate'] * 100:.1f}%" if row["trades"] else "-"
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row['regime']))}</td>"
            f"<td class='num'>{row['trades']}</td>"
            f"<td class='num'>{win}</td>"
            f"<td class='num'>{_fmt(float(row['expectancy_r']), 3)}</td>"
            f"<td class='num'>{_fmt(float(row['profit_factor']))}</td>"
            f"<td class='num'>{_fmt(float(row['total_r']))}</td>"
            "</tr>"
        )
    return f"<table>{header}{''.join(body)}</table>"


def render_html(report: ValidationReport) -> str:
    if report.robustness is None:
        robustness_html = "<p class='muted'>Not evaluated.</p>"
    else:
        cls = "pass" if report.robustness.passed else "fail"
        robustness_html = (
            f"<p class='{cls}'>"
            f"{'PASS' if report.robustness.passed else 'FAIL'} — "
            f"{report.robustness.positive}/{report.robustness.neighbours} neighbouring "
            f"configurations profitable, median {report.robustness.median_expectancy_r:+.3f}R"
            "</p>"
        )

    notes = "".join(f"<li>{html.escape(n)}</li>" for n in report.notes)
    notes_html = f"<ul class='muted'>{notes}</ul>" if notes else ""

    summary = _rows_table(report.summary_rows())

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Validation: {html.escape(report.symbol)} {html.escape(report.interval)}</title>
<style>{_CSS}</style></head>
<body>
<h1>Validation report — {html.escape(report.market)}/{html.escape(report.symbol)}</h1>
<p class="meta">Timeframe {html.escape(report.interval)} · {report.bars:,} bars ·
{report.oos.fold_count} walk-forward folds · {report.oos.trials} configurations tried</p>

<h2>Out-of-sample summary</h2>
{summary}

<h2>Regime breakdown (OOS only)</h2>
{_regimes_table(report)}
<p class="muted">Current regime: <strong>{html.escape(report.regimes.current_regime)}</strong>.
A regime counts as positive only with a meaningful sample and positive expectancy.</p>

<h2>Parameter robustness</h2>
{robustness_html}

<h2>Walk-forward folds</h2>
{_folds_table(report)}

<h2>Multiple-testing control</h2>
<p class="muted">Per-trade Sharpe {report.per_trade_sharpe:+.4f} · Deflated Sharpe
probability {report.dsr:.3f}. The Deflated Sharpe ratio accounts for the
{report.oos.trials} configurations tried; a value near 0.5 means the result is
indistinguishable from selection noise.</p>
{notes_html}

<p class="disclaimer"><strong>{html.escape(DISCLAIMER)}</strong></p>
</body></html>
"""


def write_report(
    report: ValidationReport, out_dir: Path, stem: str | None = None
) -> dict[str, Path]:
    """Write the HTML report plus CSVs for OOS trades, folds and summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = stem or f"{report.market}_{report.symbol}_{report.interval}"
    paths: dict[str, Path] = {}

    html_path = out_dir / f"{name}.html"
    html_path.write_text(render_html(report), encoding="utf-8")
    paths["html"] = html_path

    summary_path = out_dir / f"{name}_summary.csv"
    pd.DataFrame([{"metric": k, "value": v} for k, v in report.summary_rows() if k]).to_csv(
        summary_path, index=False
    )
    paths["summary"] = summary_path

    if not report.oos.trades.empty:
        trades_path = out_dir / f"{name}_trades.csv"
        report.oos.trades.to_csv(trades_path, index=False)
        paths["trades"] = trades_path

    if report.oos.folds:
        folds_path = out_dir / f"{name}_folds.csv"
        pd.DataFrame(
            [
                {
                    "fold": f.index,
                    "train_end_ts": f.train_end_ts,
                    "test_start_ts": f.test_start_ts,
                    "test_end_ts": f.test_end_ts,
                    "chosen": f.chosen,
                    "test_trades": f.test_trades,
                    "test_expectancy_r": f.test_expectancy_r,
                    "trials": f.trials,
                }
                for f in report.oos.folds
            ]
        ).to_csv(folds_path, index=False)
        paths["folds"] = folds_path

    return paths
