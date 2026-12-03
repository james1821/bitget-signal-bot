"""Metrics computed from a completed trade list and the equity curve.

Definitions are stated explicitly because "win rate" and "profit factor" are
easy to compute subtly differently, and the statistical gate depends on these
exact quantities.

All returns are net of fees and slippage. R-multiples use the realised stop
distance of each trade, so expectancy is comparable across symbols and regimes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 1e-12


@dataclass(slots=True)
class Metrics:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    avg_win_r: float = 0.0
    avg_loss_r: float = 0.0
    profit_factor: float = 0.0
    expectancy_r: float = 0.0
    total_return_pct: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown_pct: float = 0.0
    exposure_pct: float = 0.0
    avg_holding_bars: float = 0.0
    reward_risk: float = 0.0
    long_trades: int = 0
    short_trades: int = 0
    fees_paid: float = 0.0
    funding_paid: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_row(self) -> dict[str, float | int | str]:
        return {
            "trades": self.trades,
            "win_rate": round(self.win_rate, 4),
            "avg_win_r": round(self.avg_win_r, 3),
            "avg_loss_r": round(self.avg_loss_r, 3),
            "profit_factor": round(self.profit_factor, 3),
            "expectancy_r": round(self.expectancy_r, 4),
            "return_pct": round(self.total_return_pct, 2),
            "sharpe": round(self.sharpe, 2),
            "sortino": round(self.sortino, 2),
            "max_dd_pct": round(self.max_drawdown_pct, 2),
            "exposure_pct": round(self.exposure_pct, 1),
            "avg_hold": round(self.avg_holding_bars, 1),
            "long": self.long_trades,
            "short": self.short_trades,
        }


def profit_factor(r_multiples: np.ndarray) -> float:
    """Gross profit / gross loss. Returns inf for an all-winning sample."""
    gross_win = float(np.sum(r_multiples[r_multiples > 0]))
    gross_loss = float(-np.sum(r_multiples[r_multiples < 0]))
    if gross_loss < EPS:
        return float("inf") if gross_win > 0 else 0.0
    return gross_win / gross_loss


def max_drawdown(equity: np.ndarray | pd.Series) -> float:
    """Largest peak-to-trough decline as a positive percentage."""
    values = np.asarray(equity, dtype="float64")
    if values.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(values)
    safe = np.where(running_max <= 0, np.nan, running_max)
    dd = (values - running_max) / safe
    dd = dd[np.isfinite(dd)]
    return float(-dd.min() * 100.0) if dd.size else 0.0


def sharpe_ratio(returns: np.ndarray, periods_per_year: float) -> float:
    values = np.asarray(returns, dtype="float64")
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 0.0
    sd = float(values.std(ddof=1))
    if sd < EPS:
        return 0.0
    return float(values.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(returns: np.ndarray, periods_per_year: float) -> float:
    values = np.asarray(returns, dtype="float64")
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 0.0
    downside = values[values < 0]
    if downside.size == 0:
        return 0.0
    dd = float(np.sqrt(np.mean(downside**2)))
    if dd < EPS:
        return 0.0
    return float(values.mean() / dd * np.sqrt(periods_per_year))


def periods_per_year(interval_ms: int) -> float:
    """Bar frequency annualised on a 24/7 calendar."""
    return 365.0 * 24.0 * 3600.0 * 1000.0 / interval_ms


def compute_metrics(
    trades: pd.DataFrame,
    equity: pd.Series,
    *,
    bar_returns: pd.Series | None = None,
    interval_ms: int,
    exposure_bars: int,
    total_bars: int,
    reward_risk: float = 0.0,
    fees_paid: float = 0.0,
    funding_paid: float = 0.0,
) -> Metrics:
    m = Metrics()
    m.fees_paid = float(fees_paid)
    m.funding_paid = float(funding_paid)
    m.reward_risk = float(reward_risk)
    m.exposure_pct = 100.0 * exposure_bars / total_bars if total_bars else 0.0

    if equity is not None and len(equity):
        first = float(equity.iloc[0])
        last = float(equity.iloc[-1])
        m.total_return_pct = (last / first - 1.0) * 100.0 if first > 0 else 0.0
        m.max_drawdown_pct = max_drawdown(equity)
        if bar_returns is not None:
            ppy = periods_per_year(interval_ms)
            m.sharpe = sharpe_ratio(bar_returns.to_numpy(), ppy)
            m.sortino = sortino_ratio(bar_returns.to_numpy(), ppy)

    if trades is None or trades.empty:
        m.notes.append("no trades")
        return m

    r = trades["r_multiple"].to_numpy(dtype="float64")
    r = r[np.isfinite(r)]
    m.trades = int(trades.shape[0])
    m.wins = int((r > 0).sum())
    m.losses = int((r < 0).sum())
    m.win_rate = m.wins / m.trades if m.trades else 0.0
    m.avg_win_r = float(r[r > 0].mean()) if m.wins else 0.0
    m.avg_loss_r = float(r[r < 0].mean()) if m.losses else 0.0
    m.profit_factor = profit_factor(r)
    m.expectancy_r = float(r.mean()) if r.size else 0.0
    m.avg_holding_bars = float(trades["bars_held"].mean()) if "bars_held" in trades else 0.0
    if "side" in trades:
        m.long_trades = int((trades["side"] > 0).sum())
        m.short_trades = int((trades["side"] < 0).sum())
    return m
