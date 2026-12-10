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
   With a trailing stop and/or breakeven move configured, the stop level used
   on bar ``j`` is derived only from bars strictly before ``j`` (the favourable
   extreme is folded in at each bar's end, and the ATR used is bar ``j-1``'s),
   so the trail can never react to the bar currently being tested. An exit at
   a tightened level is recorded with reason ``"trail"``, not ``"stop"``.
3. A gap through the stop fills at the open, not at the stop price.
4. After an exit, ``cooldown_bars`` bars must pass before a new entry may fill.
   Entries whose stop distance is worth less than ``min_risk_cost_multiple``
   times the round-trip cost are refused outright rather than entered.
5. Positions still open after ``max_holding_bars`` are closed at that bar's close.
6. Costs (fee + slippage) are charged on entry and exit; funding accrues per bar
   held on perpetual markets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs, apply_slippage, funding_series
from bot.backtest.metrics import Metrics, compute_metrics
from bot.features.indicators import atr
from bot.strategies.base import FLAT, LONG, SHORT, RiskParams, Signals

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
    stop_overrides = (
        signals.stop_atr.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.stop_atr is not None
        else None
    )
    tp_overrides = (
        signals.take_profit_atr.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.take_profit_atr is not None
        else None
    )

    trades: list[dict[str, float]] = []
    equity_curve = np.full(n, np.nan, dtype="float64")
    equity_curve[0] = 1.0

    equity = 1.0
    pos = FLAT
    entry_price = stop_price = target_price = 0.0
    entry_index = 0
    entry_capital = 1.0
    funding_accrued = 0.0
    last_exit_index: int | None = None
    best_extreme = 0.0
    atr_at_entry = 0.0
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
        nonlocal last_exit_index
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
        last_exit_index = j
        funding_accrued = 0.0

    for j in range(1, n):
        wanted = int(desired[j - 1])

        # (1) Signal change executes at this bar's open.
        if pos != FLAT and wanted != pos:
            price = apply_slippage(opens[j], pos, opening=False, slippage_rate=costs.slippage_rate)
            close_position(j, price, "signal")
        if pos == FLAT and wanted != FLAT:
            atr_prev = atr_values[j - 1]
            cooldown_ok = last_exit_index is None or (j - last_exit_index) >= risk.cooldown_bars
            # Degenerate-market guard: a (near-)zero ATR cannot produce an
            # honest stop distance, so no position is opened. This refuses
            # flat/zero-range bars whose ATR has decayed below float noise
            # (observed on early BTC 4H bars), where dividing by a ~1e-4
            # risk_per_unit would manufacture absurd R-multiples.
            sane_atr = np.isfinite(atr_prev) and atr_prev > opens[j] * 1e-4
            if sane_atr and cooldown_ok:
                # Per-bar overrides are indexed at the signal bar (j-1), so the
                # levels for this fill depend only on data known before it.
                stop_mult = risk.stop_atr
                tp_mult = risk.take_profit_atr
                if (
                    stop_overrides is not None
                    and np.isfinite(stop_overrides[j - 1])
                    and stop_overrides[j - 1] > 0
                ):
                    stop_mult = float(stop_overrides[j - 1])
                if (
                    tp_overrides is not None
                    and np.isfinite(tp_overrides[j - 1])
                    and tp_overrides[j - 1] > 0
                ):
                    tp_mult = float(tp_overrides[j - 1])
                # Minimum-edge filter: a stop distance worth less than its own
                # round-trip cost can only lose money, so refuse the entry.
                edge_ok = True
                if risk.min_risk_cost_multiple > 0:
                    edge_ok = stop_mult * atr_prev >= (
                        risk.min_risk_cost_multiple * opens[j] * costs.round_trip_cost_rate()
                    )
                if edge_ok:
                    pos = LONG if wanted > 0 else -1
                    entry_price = apply_slippage(
                        opens[j], pos, opening=True, slippage_rate=costs.slippage_rate
                    )
                    stop_price = entry_price - pos * stop_mult * atr_prev
                    target_price = entry_price + pos * tp_mult * atr_prev
                    entry_index = j
                    entry_capital = equity
                    funding_accrued = 0.0
                    atr_at_entry = float(atr_prev)
                    best_extreme = float(entry_price)
                else:
                    pos = FLAT
            else:
                pos = FLAT

        # (2) Intrabar stop/target management. Never on the signal bar itself,
        #     but the entry bar's own range may legitimately hit a level.
        if pos != FLAT:
            exit_price: float | None = None
            reason = ""
            # Effective stop for THIS bar. best_extreme contains only bars < j
            # (folded at step 6) and the ATR used is bar j-1's, so neither the
            # trail nor the breakeven move can react to the bar under test.
            eff_stop = stop_price
            stop_reason = "stop"
            atr_prev_bar = atr_values[j - 1]
            if risk.trail_atr > 0 and np.isfinite(atr_prev_bar) and atr_prev_bar > 0:
                candidate = best_extreme - pos * risk.trail_atr * atr_prev_bar
                if (pos == LONG and candidate > eff_stop) or (
                    pos == SHORT and candidate < eff_stop
                ):
                    eff_stop = float(candidate)
                    stop_reason = "trail"
            if risk.breakeven_atr > 0 and atr_at_entry > 0:
                excursion = pos * (best_extreme - entry_price)
                be_active = excursion >= risk.breakeven_atr * atr_at_entry
                be_better = (pos == LONG and entry_price > eff_stop) or (
                    pos == SHORT and entry_price < eff_stop
                )
                if be_active and be_better:
                    eff_stop = float(entry_price)
                    stop_reason = "trail"
            if pos == LONG:
                gap_stop = opens[j] <= eff_stop
                hit_stop = lows[j] <= eff_stop
                gap_target = opens[j] >= target_price
                hit_target = highs[j] >= target_price
                if risk.intrabar_priority == "target_first" and (hit_target or gap_target):
                    if gap_target:
                        exit_price, reason = opens[j], "target"
                    elif hit_target:
                        exit_price, reason = target_price, "target"
                if exit_price is None and (gap_stop or hit_stop):
                    exit_price = opens[j] if gap_stop else eff_stop
                    reason = stop_reason
                if exit_price is None and (gap_target or hit_target):
                    exit_price = opens[j] if gap_target else target_price
                    reason = "target"
            else:
                gap_stop = opens[j] >= eff_stop
                hit_stop = highs[j] >= eff_stop
                gap_target = opens[j] <= target_price
                hit_target = lows[j] <= target_price
                if risk.intrabar_priority == "target_first" and (hit_target or gap_target):
                    if gap_target:
                        exit_price, reason = opens[j], "target"
                    elif hit_target:
                        exit_price, reason = target_price, "target"
                if exit_price is None and (gap_stop or hit_stop):
                    exit_price = opens[j] if gap_stop else eff_stop
                    reason = stop_reason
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

        # (6) Fold this bar's extreme into the favourable-extreme tracker.
        # Doing it here, after every intrabar decision for bar j, is what
        # keeps the trailing stop causal: bar j's high can only affect the
        # stop level used from bar j+1 onwards.
        if pos != FLAT:
            if pos == LONG:
                best_extreme = max(best_extreme, float(highs[j]))
            else:
                best_extreme = min(best_extreme, float(lows[j]))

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
