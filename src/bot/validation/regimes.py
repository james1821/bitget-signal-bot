"""Regime-conditional performance.

An edge that only exists in a bull market is a leveraged long position wearing a
costume. The gate requires performance in at least two of three regimes and that
the *current* regime is one where the strategy historically works.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.features.regimes import BEAR, BULL, SIDEWAYS, label_regimes

EPS = 1e-12


@dataclass(slots=True)
class RegimeStats:
    regime: str
    trades: int = 0
    win_rate: float = 0.0
    expectancy_r: float = 0.0
    profit_factor: float = 0.0
    total_r: float = 0.0

    def as_row(self) -> dict[str, float | int | str]:
        return {
            "regime": self.regime,
            "trades": self.trades,
            "win_rate": round(self.win_rate, 4),
            "expectancy_r": round(self.expectancy_r, 3),
            "profit_factor": round(self.profit_factor, 2),
            "total_r": round(self.total_r, 2),
        }


@dataclass(slots=True)
class RegimeReport:
    stats: dict[str, RegimeStats] = field(default_factory=dict)
    current_regime: str = SIDEWAYS
    positive_regimes: int = 0
    notes: list[str] = field(default_factory=list)

    def as_rows(self) -> list[dict[str, float | int | str]]:
        return [self.stats[r].as_row() for r in (BULL, BEAR, SIDEWAYS) if r in self.stats]


def _pf(r: np.ndarray) -> float:
    win = float(r[r > 0].sum())
    loss = float(-r[r < 0].sum())
    if loss < EPS:
        return float("inf") if win > 0 else 0.0
    return win / loss


def attach_regimes(
    frame: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    trend_n: int = 200,
    slope_n: int = 20,
    vol_n: int = 100,
) -> pd.DataFrame:
    """Tag each trade with the regime prevailing at its entry bar.

    Regimes are computed on the price frame and joined by timestamp, so a trade is
    attributed to the market state that was observable when it was opened.
    """
    if trades.empty:
        return trades
    labels = label_regimes(frame, trend_n=trend_n, slope_n=slope_n, vol_n=vol_n)
    lookup = pd.Series(labels.to_numpy(), index=frame["ts"].to_numpy())
    tagged = trades.copy()
    tagged["regime"] = lookup.reindex(tagged["entry_ts"].to_numpy()).to_numpy()
    tagged["regime"] = tagged["regime"].fillna(SIDEWAYS)
    return tagged


def evaluate_regimes(
    tagged_trades: pd.DataFrame, frame: pd.DataFrame | None = None
) -> RegimeReport:
    """Summarise OOS performance per regime and count profitable regimes.

    A regime counts as positive only if it has a meaningful sample *and* positive
    expectancy. Counting a 3-trade regime as "works in bear markets" would be
    exactly the kind of loose claim this project exists to avoid.
    """
    report = RegimeReport()
    if tagged_trades.empty:
        report.notes.append("no out-of-sample trades to split by regime")
        return report

    total = 0
    for regime in (BULL, BEAR, SIDEWAYS):
        subset = tagged_trades[tagged_trades["regime"] == regime]
        r = subset["r_multiple"].to_numpy(dtype="float64")
        r = r[np.isfinite(r)]
        stats = RegimeStats(regime=regime, trades=int(r.size))
        if r.size:
            stats.win_rate = float((r > 0).mean())
            stats.expectancy_r = float(r.mean())
            stats.profit_factor = float(_pf(r))
            stats.total_r = float(r.sum())
            total += int(r.size)
        report.stats[regime] = stats

    min_sample = max(5, int(0.05 * total))
    report.positive_regimes = sum(
        1 for s in report.stats.values() if s.trades >= min_sample and s.expectancy_r > 0
    )

    if frame is not None and len(frame):
        labels = label_regimes(frame)
        report.current_regime = str(labels.iloc[-1])
    return report
