"""Deterministic single-position backtest engine.

Why a hand-written engine rather than vectorbt or backtesting.py
---------------------------------------------------------------
* Neither library accrues **funding** per settlement period, which perpetual
  backtests require.
* Intrabar stop/target precedence is the difference between a plausible and a
  fantasy equity curve. Here it is an explicit, tested rule.
* The no-look-ahead guarantee is structural: signals are indexed at the bar that
  produced them and are only ever filled on the *next* bar's open.

Execution model
---------------
1. A signal computed from bar ``j-1``'s close is executed at bar ``j``'s open.
2. While a position is open, its stop and target are checked against bar ``j``'s
   high/low. If both are inside the bar's range, ``intrabar_priority`` decides,
   defaulting to the pessimistic assumption that the stop filled first.
3. A gap through the stop fills at the open, not at the stop price.
4. Positions still open after ``max_holding_bars`` are closed at that bar's close.
5. Costs (fee + slippage) are charged on entry and exit; funding accrues per bar
   held on perpetual markets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs, apply_slippage, funding_series
from bot.backtest.metrics import Metrics, compute_metrics
from bot.features.indicators import atr
from bot.strategies.base import FLAT, LONG, RiskParams, Signals

EPS = 1e-12


@dataclass(slots=True)
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    metrics: Metrics
    exposure_bars: int
    bars: int
    notes: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.trades.empty

    def trade_returns(self) -> np.ndarray:
        if self.trades.empty:
            return np.zeros(0, dtype="float64")
        return self.trades["r_multiple"].to_numpy(dtype="float64")


TRADE_COLUMNS = [
    "entry_ts",
    "exit_ts",
    "side",
    "entry_price",
    "exit_price",
    "stop_price",
    "target_price",
    "risk_per_unit",
    "bars_held",
    "exit_reason",
    "gross_r",
    "r_multiple",
    "return_pct",
    "fees_paid",
    "funding_paid",
]


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in TRADE_COLUMNS})


def run_backtest(
    df: pd.DataFrame,
    signals: Signals,
    *,
    risk: RiskParams,
    costs: Costs,
    interval_ms: int,
    now_ms: int | None = None,
    perp: bool = False,
) -> BacktestResult:
    """Run one strategy configuration over one price frame."""
    if len(signals.position) != len(df):
        raise ValueError("signal length must match frame length")
    if df.empty:
        return BacktestResult(_empty_trades(), pd.Series(dtype="float64"), Metrics(), 0, 0)

    frame = df.reset_index(drop=True)
    position_series = signals.position.reset_index(drop=True).fillna(FLAT).astype("int16")

    ts = frame["ts"].to_numpy(dtype="int64")
    opens = frame["open"].to_numpy(dtype="float64")
    highs = frame["high"].to_numpy(dtype="float64")
    lows = frame["low"].to_numpy(dtype="float64")
    closes = frame["close"].to_numpy(dtype="float64")
    atr_values = atr(frame["high"], frame["low"], frame["close"], risk.atr_n).to_numpy("float64")
    funding = (
        funding_series(frame).to_numpy("float64") if perp else np.zeros(len(frame), dtype="float64")
    )

    n = len(frame)
    desired = position_series.to_numpy(dtype="int16")

    trades: list[dict[str, float]] = []
    equity_curve = np.full(n, np.nan, dtype="float64")
    equity_curve[0] = 1.0

    equity = 1.0
    pos = FLAT
    entry_price = stop_price = target_price = 0.0
    entry_index = 0
    entry_capital = 1.0
    funding_accrued = 0.0
    exposure_bars = 0
    fee_paid_total = 0.0
    funding_paid_total = 0.0

    entry_cost = costs.entry_cost_rate()
    exit_cost = costs.exit_cost_rate()
    # Conservative mark-to-market haircut: assumes both legs' costs are owed from
    # the moment the position is opened.
    mtm_cost = entry_cost + exit_cost

    def close_position(j: int, price: float, reason: str) -> None:
        nonlocal equity, pos, funding_accrued, fee_paid_total, funding_paid_total
        side = pos
        gross_per_unit = side * (price - entry_price)
        fees_per_unit = (entry_price + price) * costs.fee_rate
        net_per_unit = gross_per_unit - fees_per_unit + funding_accrued
        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit < EPS:
            risk_per_unit = EPS

        trades.append(
            {
                "entry_ts": float(ts[entry_index]),
                "exit_ts": float(ts[j]),
                "side": float(side),
                "entry_price": float(entry_price),
                "exit_price": float(price),
                "stop_price": float(stop_price),
                "target_price": float(target_price),
                "risk_per_unit": float(risk_per_unit),
                "bars_held": float(j - entry_index),
                "exit_reason": reason,
                "gross_r": float(gross_per_unit / risk_per_unit),
                "r_multiple": float(net_per_unit / risk_per_unit),
                "return_pct": float(net_per_unit / entry_price * 100.0),
                "fees_paid": float(fees_per_unit * entry_capital / entry_price),
                "funding_paid": float(-funding_accrued * entry_capital / entry_price),
            }
        )

        # Compound realised equity in return space.
        equity = entry_capital * (1.0 + net_per_unit / entry_price)
        fee_paid_total += fees_per_unit * entry_capital / entry_price
        funding_paid_total += -funding_accrued * entry_capital / entry_price
        pos = FLAT
        funding_accrued = 0.0

    for j in range(1, n):
        wanted = int(desired[j - 1])

        # (1) Signal change executes at this bar's open.
        if pos != FLAT and wanted != pos:
            price = apply_slippage(opens[j], pos, opening=False, slippage_rate=costs.slippage_rate)
            close_position(j, price, "signal")
        if pos == FLAT and wanted != FLAT:
            atr_prev = atr_values[j - 1]
            if np.isfinite(atr_prev) and atr_prev > 0:
                pos = LONG if wanted > 0 else -1
                entry_price = apply_slippage(
                    opens[j], pos, opening=True, slippage_rate=costs.slippage_rate
                )
                stop_price = entry_price - pos * risk.stop_atr * atr_prev
                target_price = entry_price + pos * risk.take_profit_atr * atr_prev
                entry_index = j
                entry_capital = equity
                funding_accrued = 0.0
            else:
                pos = FLAT

        # (2) Intrabar stop/target management. Never on the signal bar itself,
        #     but the entry bar's own range may legitimately hit a level.
        if pos != FLAT:
            exit_price: float | None = None
            reason = ""
            if pos == LONG:
                gap_stop = opens[j] <= stop_price
                hit_stop = lows[j] <= stop_price
                gap_target = opens[j] >= target_price
                hit_target = highs[j] >= target_price
                if risk.intrabar_priority == "target_first" and (hit_target or gap_target):
                    if gap_target:
                        exit_price, reason = opens[j], "target"
                    elif hit_target:
                        exit_price, reason = target_price, "target"
                if exit_price is None and (gap_stop or hit_stop):
                    exit_price = opens[j] if gap_stop else stop_price
                    reason = "stop"
                if exit_price is None and (gap_target or hit_target):
                    exit_price = opens[j] if gap_target else target_price
                    reason = "target"
            else:
                gap_stop = opens[j] >= stop_price
                hit_stop = highs[j] >= stop_price
                gap_target = opens[j] <= target_price
                hit_target = lows[j] <= target_price
                if risk.intrabar_priority == "target_first" and (hit_target or gap_target):
                    if gap_target:
                        exit_price, reason = opens[j], "target"
                    elif hit_target:
                        exit_price, reason = target_price, "target"
                if exit_price is None and (gap_stop or hit_stop):
                    exit_price = opens[j] if gap_stop else stop_price
                    reason = "stop"
                if exit_price is None and (gap_target or hit_target):
                    exit_price = opens[j] if gap_target else target_price
                    reason = "target"

            if exit_price is not None:
                # A gap can only be worse than the level, never better.
                price = apply_slippage(
                    exit_price, pos, opening=False, slippage_rate=costs.slippage_rate
                )
                close_position(j, price, reason)

        # (3) Funding accrues for every bar held, including the entry bar.
        if pos != FLAT:
            funding_accrued += -pos * entry_price * funding[j]

        # (4) Time stop at this bar's close.
        if pos != FLAT and (j - entry_index) >= risk.max_holding_bars:
            price = apply_slippage(closes[j], pos, opening=False, slippage_rate=costs.slippage_rate)
            close_position(j, price, "timeout")

        # (5) Mark-to-market equity curve.
        if pos != FLAT:
            unrealised = pos * (closes[j] - entry_price) / entry_price
            equity_curve[j] = entry_capital * (1.0 + unrealised - mtm_cost)
            exposure_bars += 1
        else:
            equity_curve[j] = equity

    # A position still open at the very end is closed at the last close so it is
    # counted rather than silently dropped.
    if pos != FLAT:
        price = apply_slippage(closes[-1], pos, opening=False, slippage_rate=costs.slippage_rate)
        close_position(n - 1, price, "end_of_data")
        equity_curve[-1] = equity

    equity_curve = pd.Series(equity_curve).ffill().fillna(1.0)
    bar_returns = equity_curve.pct_change().fillna(0.0)

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else _empty_trades()
    metrics = compute_metrics(
        trades_df,
        equity_curve,
        bar_returns=bar_returns,
        interval_ms=interval_ms,
        exposure_bars=exposure_bars,
        total_bars=max(n - 1, 1),
        reward_risk=risk.reward_risk,
        fees_paid=fee_paid_total,
        funding_paid=funding_paid_total,
    )

    if now_ms is not None and not trades_df.empty:
        # Nothing may be recorded as exiting in the future.
        latest_exit = float(trades_df["exit_ts"].max())
        if latest_exit > now_ms:
            raise AssertionError("backtest produced a trade that exits in the future")

    return BacktestResult(
        trades=trades_df,
        equity=equity_curve,
        metrics=metrics,
        exposure_bars=exposure_bars,
        bars=n,
    )
