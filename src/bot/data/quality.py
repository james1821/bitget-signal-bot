"""Data-quality checks and the coverage report.

Checks are pure functions over a normalised frame so they can be unit-tested
without network access, and so the same code runs on stored data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bot.data.intervals import interval_ms
from bot.data.storage import COLUMNS

# A series shorter than this cannot support the Phase 3 walk-forward windows,
# let alone reach the gate's minimum out-of-sample trade count.
MIN_BARS_FOR_VALIDATION = 500


@dataclass(slots=True)
class QualityReport:
    symbol: str
    market: str
    interval: str
    row_count: int = 0
    first_ms: int | None = None
    last_ms: int | None = None
    duplicate_ts: int = 0
    missing_bars: int = 0
    zero_volume_bars: int = 0
    outlier_bars: int = 0
    non_positive_prices: int = 0
    gap_starts: list[int] = field(default_factory=list, repr=False)
    problems: list[str] = field(default_factory=list)

    @property
    def gap_count(self) -> int:
        """Distinct interior holes in the bar sequence.

        Two missing bars inside one hole count as 1 gap, which matches what a
        human means by "a gap"; `missing_bars` counts individual bars.
        """
        return len(self.gap_starts)

    @property
    def span_days(self) -> float:
        if self.first_ms is None or self.last_ms is None:
            return 0.0
        return (self.last_ms - self.first_ms) / 86_400_000

    @property
    def is_clean(self) -> bool:
        return not self.problems

    def as_row(self) -> dict[str, Any]:
        return {
            "market": self.market,
            "symbol": self.symbol,
            "interval": self.interval,
            "rows": self.row_count,
            "first": _fmt_ms(self.first_ms),
            "last": _fmt_ms(self.last_ms),
            "span_days": round(self.span_days, 1),
            "gaps": self.gap_count,
            "missing_bars": self.missing_bars,
            "dupes": self.duplicate_ts,
            "zero_vol": self.zero_volume_bars,
            "outliers": self.outlier_bars,
            "bad_prices": self.non_positive_prices,
        }


def _fmt_ms(ms: int | None) -> str:
    if ms is None:
        return ""
    return pd.to_datetime(ms, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")


def check_frame(
    frame: pd.DataFrame,
    *,
    symbol: str,
    market: str,
    interval: str,
    outlier_sigma: float = 12.0,
    check_gaps: bool = True,
    session_gapped: bool = False,
) -> QualityReport:
    """Run the standard quality battery over one symbol/interval frame.

    ``session_gapped`` marks instruments that only trade during exchange
    session hours (tokenised stocks). Their overnight and weekend holes are
    market structure, not data loss, so the counts are still reported but they
    are not raised as problems.
    """
    report = QualityReport(symbol=symbol, market=market, interval=interval)
    if frame is None or frame.empty:
        report.problems.append("empty")
        return report

    missing_cols = [c for c in COLUMNS if c not in frame.columns]
    if missing_cols:
        report.problems.append(f"missing columns: {', '.join(missing_cols)}")
        return report

    report.row_count = len(frame)
    report.first_ms = int(frame["ts"].min())
    report.last_ms = int(frame["ts"].max())

    report.duplicate_ts = int(frame["ts"].duplicated().sum())
    if report.duplicate_ts:
        report.problems.append(f"{report.duplicate_ts} duplicate timestamps")

    prices = frame[["open", "high", "low", "close"]]
    report.non_positive_prices = int((prices <= 0).any(axis=1).sum())
    if report.non_positive_prices:
        report.problems.append(f"{report.non_positive_prices} bars with non-positive prices")

    report.zero_volume_bars = int((frame["volume"] <= 0).sum())

    inverted = int((frame["high"] < frame["low"]).sum())
    if inverted:
        report.problems.append(f"{inverted} bars with high < low")

    report.outlier_bars = _count_return_outliers(frame["close"], outlier_sigma)
    if report.outlier_bars:
        report.problems.append(
            f"{report.outlier_bars} return outliers beyond {outlier_sigma:g} sigma"
        )

    if check_gaps:
        _check_gaps(frame["ts"], interval, report, session_gapped=session_gapped)

    return report


def _count_return_outliers(close: pd.Series, sigma: float) -> int:
    """Count bars whose close-to-close return is an extreme robust outlier.

    Uses median/MAD rather than mean/std so a handful of genuine large moves do
    not mask a single corrupt print.
    """
    values = close.to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret = np.diff(np.log(values))
    log_ret = log_ret[np.isfinite(log_ret)]
    if log_ret.size < 30:
        return 0
    median = float(np.median(log_ret))
    mad = float(np.median(np.abs(log_ret - median)))
    if mad == 0.0:
        return 0
    # 1.4826 scales MAD to a std-equivalent for normal data.
    robust_z = np.abs(log_ret - median) / (1.4826 * mad)
    return int((robust_z > sigma).sum())


def _check_gaps(
    ts: pd.Series, interval: str, report: QualityReport, *, session_gapped: bool = False
) -> None:
    """Detect interior holes relative to the symbol's own modal bar spacing.

    The modal step is used rather than the nominal interval so that tokenised
    stocks, which only trade during US sessions, are not flagged for every
    overnight and weekend closure. Genuine intra-session loss still shows up.

    For ``session_gapped`` instruments the counts are recorded but not raised as
    problems: a gap between Friday's close and Monday's open is the market
    calendar, not a download failure.
    """
    steps = ts.diff().dropna()
    if steps.empty:
        return
    expected = interval_ms(interval)
    modes = steps.mode()
    modal = int(modes.iloc[0]) if not modes.empty else expected
    unit = max(expected, modal)

    hole_mask = steps > unit
    if not hole_mask.any():
        return

    positions = np.flatnonzero(hole_mask.to_numpy())
    missing = 0
    gap_starts: list[int] = []
    ts_values = ts.to_numpy()
    for pos in positions:
        step = int(steps.iloc[pos])
        bars_missing = int(round(step / unit)) - 1
        if bars_missing > 0:
            missing += bars_missing
            # index pos corresponds to the bar before the hole (diff shifts by 1)
            gap_starts.append(int(ts_values[pos]))

    report.missing_bars = missing
    report.gap_starts = gap_starts
    if missing and not session_gapped:
        report.problems.append(f"{missing} missing bars across {len(gap_starts)} gaps")


def coverage_table(reports: list[QualityReport]) -> pd.DataFrame:
    if not reports:
        return pd.DataFrame()
    return pd.DataFrame([r.as_row() for r in reports])


COVERAGE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("market", "market"),
    ("symbol", "symbol"),
    ("interval", "tf"),
    ("rows", "bars"),
    ("first", "first bar (UTC)"),
    ("last", "last bar (UTC)"),
    ("span_days", "days"),
    ("gaps", "gaps"),
    ("missing_bars", "missing"),
    ("dupes", "dupes"),
    ("zero_vol", "zero vol"),
    ("outliers", "outliers"),
    ("bad_prices", "bad px"),
)


def coverage_view(reports: list[QualityReport]) -> list[list[str]]:
    """Render coverage rows as plain strings, one list per report.

    Kept separate from the DataFrame so the CLI can build a Rich table with full
    headers; letting Rich auto-size a wide DataFrame truncated the headings.
    """
    table = coverage_table(reports)
    if table.empty:
        return []
    return [
        [str(row[source]) for source, _header in COVERAGE_COLUMNS]
        for _, row in table.iterrows()
    ]
