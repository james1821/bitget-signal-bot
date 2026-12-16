"""Backtest analytics for the interactive tester.

Answers four questions about one strategy on one series, from local public data
only (no network, no credentials):

1. win rate, with a confidence interval rather than a bare percentage
2. position sizing implied by fixed-fractional risk, and the leverage that implies
3. how gains and drawdowns scale with leverage, including where it ruins you
4. the take-profit / stop-loss ratio actually realised

Computed as a pure function of the frame so it can be called from an HTTP handler
without any risk of mutating state.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bot.analytics.trade_chart import build_trade_records
from bot.backtest.costs import Costs
from bot.backtest.metrics import periods_per_year
from bot.backtest.runner import run_candidate, warmup_bars
from bot.data.intervals import interval_ms
from bot.strategies import get_combined, get_strategy, resolve_strategy_name
from bot.strategies.base import Candidate, RiskParams
from bot.validation.stats import wilson_interval

# Leverage levels shown in the table. Deliberately includes levels that will ruin
# the account, because the point of the table is to show that cost, not to sell
# higher leverage.
LEVERAGE_LEVELS = (1, 2, 3, 5, 10)


@dataclass(slots=True)
class LeverageRow:
    leverage: float
    total_return_pct: float
    max_drawdown_pct: float
    final_equity: float
    ruined: bool
    ruin_trade: int | None = None
    # Money figures, so the UI never derives them inconsistently.
    start_equity: float = 0.0
    profit: float = 0.0
    max_drawdown_amount: float = 0.0

    def as_row(self) -> dict[str, Any]:
        return {
            "leverage": self.leverage,
            "total_return_pct": round(self.total_return_pct, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "final_equity": round(self.final_equity, 2),
            "start_equity": round(self.start_equity, 2),
            "profit": round(self.profit, 2),
            "max_drawdown_amount": round(self.max_drawdown_amount, 2),
            "ruined": self.ruined,
            "ruin_trade": self.ruin_trade,
        }


@dataclass(slots=True)
class BacktestReport:
    symbol: str
    market: str
    timeframe: str
    strategy: str
    params: dict[str, Any]
    bars: int
    trades: int
    win_rate: float
    win_rate_lower: float
    win_rate_upper: float
    expectancy_r: float
    profit_factor: float
    max_drawdown_pct: float
    total_return_pct: float

    # sizing
    equity: float
    risk_pct: float
    avg_stop_distance_pct: float
    avg_position_notional: float
    avg_implied_leverage: float
    max_implied_leverage: float

    # take-profit / stop-loss
    tp_sl_ratio: float
    avg_win_r: float
    avg_loss_r: float

    leverage: list[LeverageRow] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    trade_records: list[dict[str, Any]] = field(default_factory=list)
    indicator_label: str = ""
    # Kept off the JSON surface: the exact frame/trades the engine saw, used to
    # serve candlestick charts for a selected trade without recomputing levels.
    chart_frame: pd.DataFrame | None = field(default=None, repr=False)
    chart_trades: pd.DataFrame | None = field(default=None, repr=False)

    # Duration, in three senses, because "how long" means different things:
    #   - how long the backtest took to compute (runtime_ms)
    #   - how much history the result covers (period_days)
    #   - how long each trade was actually held (avg_holding_bars / _hours)
    runtime_ms: float = 0.0
    period_days: float = 0.0
    period_start: str = ""
    period_end: str = ""
    avg_holding_bars: float = 0.0
    avg_holding_hours: float = 0.0
    median_holding_bars: float = 0.0
    max_holding_bars: float = 0.0
    min_holding_bars: float = 0.0
    # Bars per year for this timeframe, used to express holding time in hours.
    bars_per_year: float = 0.0
    # Compounded returns across many trades are a mathematical scaling, not a
    # forecast. Surfaced separately so the UI can label it without burying it.
    compounding_warning: str = ""
    # Money figures, derived from the 1x row so every number on screen agrees.
    profit: float = 0.0
    final_equity: float = 0.0
    max_drawdown_amount: float = 0.0

    # Buy-and-hold benchmark over the SAME selected period: what doing
    # nothing (buy at the first selected open, hold to the last close) would
    # have made of the same fund. The honest yardstick for any strategy.
    bh_final_equity: float = 0.0
    bh_profit: float = 0.0
    bh_return_pct: float = 0.0
    bh_start_price: float = 0.0
    bh_end_price: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "market": self.market,
            "timeframe": self.timeframe,
            "strategy": self.strategy,
            "params": self.params,
            "bars": self.bars,
            "trades": self.trades,
            "win_rate": round(self.win_rate, 4),
            "win_rate_lower": round(self.win_rate_lower, 4),
            "win_rate_upper": round(self.win_rate_upper, 4),
            "expectancy_r": round(self.expectancy_r, 4),
            "profit_factor": (
                None if not np.isfinite(self.profit_factor) else round(self.profit_factor, 3)
            ),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "profit": round(self.profit, 2),
            "final_equity": round(self.final_equity, 2),
            "max_drawdown_amount": round(self.max_drawdown_amount, 2),
            "bh_final_equity": round(self.bh_final_equity, 2),
            "bh_profit": round(self.bh_profit, 2),
            "bh_return_pct": round(self.bh_return_pct, 2),
            "bh_start_price": round(self.bh_start_price, 6),
            "bh_end_price": round(self.bh_end_price, 6),
            "equity": self.equity,
            "risk_pct": self.risk_pct,
            "avg_stop_distance_pct": round(self.avg_stop_distance_pct, 4),
            "avg_position_notional": round(self.avg_position_notional, 2),
            "avg_implied_leverage": round(self.avg_implied_leverage, 3),
            "max_implied_leverage": round(self.max_implied_leverage, 3),
            "tp_sl_ratio": (
                None if not np.isfinite(self.tp_sl_ratio) else round(self.tp_sl_ratio, 3)
            ),
            "indicator_label": self.indicator_label,
            "avg_win_r": round(self.avg_win_r, 3),
            "avg_loss_r": round(self.avg_loss_r, 3),
            "leverage_table": [row.as_row() for row in self.leverage],
            "trade_records": self.trade_records,
            "compounding_warning": self.compounding_warning,
            "runtime_ms": round(self.runtime_ms, 1),
            "period_days": round(self.period_days, 1),
            "period_start": self.period_start,
            "period_end": self.period_end,
            "avg_holding_bars": round(self.avg_holding_bars, 1),
            "avg_holding_hours": round(self.avg_holding_hours, 1),
            "median_holding_bars": round(self.median_holding_bars, 1),
            "max_holding_bars": round(self.max_holding_bars, 1),
            "min_holding_bars": round(self.min_holding_bars, 1),
            "bars_per_year": round(self.bars_per_year, 1),
            "equity_curve": self.equity_curve,
            "notes": self.notes,
        }


def _curve_at_leverage(
    r_multiples: np.ndarray, *, risk_pct: float, leverage: float, start: float
) -> tuple[np.ndarray, LeverageRow]:
    """Compound the trade sequence at a given leverage, with a ruin check.

    Ruin is modelled honestly: if a single trade's loss multiplied by leverage
    exceeds the remaining equity, the account is gone and no later trade can
    rescue it. That is why leverage rows past a certain level read as ruined
    rather than merely negative.
    """
    curve = [start]
    equity = start
    ruined = False
    ruin_trade: int | None = None

    for index, r in enumerate(r_multiples):
        step = float(r) * risk_pct * leverage
        if step <= -1.0:
            equity = 0.0
            curve.append(equity)
            ruined = True
            ruin_trade = index + 1
            # Once ruined, later trades cannot restore capital.
            curve.extend([0.0] * (len(r_multiples) - index - 1))
            break
        equity *= 1.0 + step
        if equity <= 0:
            equity = 0.0
            ruined = True
            ruin_trade = index + 1
            curve.extend([0.0] * (len(r_multiples) - index - 1))
            break
        curve.append(equity)

    values = np.asarray(curve, dtype="float64")
    peak = np.maximum.accumulate(values)
    safe_peak = np.where(peak == 0, np.nan, peak)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_frac = (values - peak) / safe_peak
        # Drawdown in money: how far below the running peak, in cash.
        dd_money = peak - values
    dd_finite = dd_frac[np.isfinite(dd_frac)]
    max_dd_pct = float(-dd_finite.min() * 100.0) if dd_finite.size else 0.0
    max_dd_money = float(np.nanmax(dd_money)) if dd_money.size else 0.0

    final_value = float(values[-1])
    row = LeverageRow(
        leverage=leverage,
        total_return_pct=float((final_value / start - 1.0) * 100.0),
        max_drawdown_pct=max_dd_pct if not ruined else 100.0,
        final_equity=final_value,
        ruined=ruined,
        ruin_trade=ruin_trade,
        start_equity=float(start),
        profit=float(final_value - start),
        max_drawdown_amount=max_dd_money if not ruined else float(start),
    )
    return values, row


def run_report(
    frame: pd.DataFrame,
    *,
    market: str,
    symbol: str,
    timeframe: str,
    strategy: str,
    params: dict[str, Any] | None = None,
    risk: RiskParams | None = None,
    costs: Costs | None = None,
    equity: float = 1000.0,
    risk_pct: float = 0.01,
    curve_points: int = 300,
    year: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    max_trades: int | None = None,
) -> BacktestReport:
    """Backtest one configuration and return everything the tester displays."""
    if frame is None or frame.empty:
        raise ValueError(f"no data for {market}/{symbol} {timeframe}")

    # Combinations are named instances, not classes, so they are constructed
    # rather than looked up. Everything downstream is identical, which is what
    # makes a combined result comparable to a single-strategy one.
    if strategy.startswith("combo:"):
        instance = get_combined(strategy)
    else:
        strategy = resolve_strategy_name(strategy)
        instance = get_strategy(strategy)(**(params or {}))
    if getattr(instance, "name", "") == "sr_perp":
        if timeframe != "15m":
            raise ValueError(
                "sr_perp (S/R Perp 15m) uses 15m execution bars; select the 15m timeframe"
            )
        # The S/R strategy consumes causal support/resistance and context
        # columns rather than raw OHLCV alone. Build them on the full frame so
        # date filtering below never removes the history that makes them causal.
        from bot.features.sr_levels import SRConfig
        from bot.validation.sr_research import build_feature_frame

        frame = build_feature_frame(frame, SRConfig())
    if getattr(instance, "name", "") == "Claudes_SupandRes":
        if timeframe != "15m":
            raise ValueError(
                "Claudes_SupandRes uses 15m execution bars; select the 15m timeframe"
            )
    if risk is not None:
        resolved_risk = risk
    elif hasattr(instance, "risk_for_params"):
        resolved_risk = instance.risk_for_params(instance.params)
    else:
        resolved_risk = instance.default_risk() or RiskParams()
    candidate = Candidate(instance, resolved_risk)
    if costs is None and hasattr(instance, "costs_from_params"):
        costs = instance.costs_from_params(
            instance.params, funding_enabled=market != "SPOT"
        )

    started = time.perf_counter()

    # Duration selection: keep the warm-up prefix BEFORE any date filtering so
    # indicators are still causal and warm at the first selected bar. `year`
    # selects that calendar year (UTC); explicit dates override it.
    warm = warmup_bars(candidate)
    window = frame
    if year is not None:
        year_ts = pd.to_datetime(f"{int(year):04d}-01-01", utc=True)
        start_ms = int(year_ts.value // 1_000_000)
        end_ms = int((year_ts + pd.offsets.DateOffset(years=1)).value // 1_000_000)
        window = frame[(frame["ts"] >= start_ms) & (frame["ts"] < end_ms)]
    if date_from:
        start_ms = int(pd.to_datetime(date_from, utc=True).value // 1_000_000)
        window = window[window["ts"] >= start_ms]
    if date_to:
        end_ms = int(pd.to_datetime(date_to, utc=True).value // 1_000_000) + 86_400_000
        window = window[window["ts"] < end_ms]

    # Bar-level slice: indices into `window` for indicator warm-up. The engine
    # then sees only the selected bars (plus warm-up lead-in), never the rest.
    warm_in_window = min(warm, max(0, len(window) - 30))
    trimmed = (
        window.iloc[warm_in_window:].reset_index(drop=True)
        if len(window) > warm_in_window
        else window.iloc[0:0]
    )
    if len(trimmed) < 30:
        raise ValueError("not enough bars after indicator warm-up in the selected period")

    result = run_candidate(
        trimmed,
        candidate,
        interval=timeframe,
        costs=costs or Costs(),
        perp=market != "SPOT",
    )
    res = result.result
    trades = res.trades
    metrics = res.metrics

    if trades.empty:
        raise ValueError("this configuration produced no trades on this series")

    # First-N-trades cap: the engine already ran the whole selected period;
    # truncate the trade list so every downstream figure (curve, leverage,
    # duration) describes exactly the first N trades chronologically.
    if max_trades is not None and len(trades) > max_trades:
        trades = trades.iloc[:max_trades].reset_index(drop=True)

    r = trades["r_multiple"].to_numpy(dtype="float64")
    r = r[np.isfinite(r)]
    wins = int((r > 0).sum())
    ci = wilson_interval(wins, int(r.size))

    # --- sizing: implied by risking `risk_pct` per 1R against the ATR stop
    stops = (trades["entry_price"] - trades["stop_price"]).abs()
    stop_distance_pct = (stops / trades["entry_price"]).replace([np.inf, -np.inf], np.nan).dropna()
    avg_stop_pct = float(stop_distance_pct.mean()) if len(stop_distance_pct) else 0.0
    # notional = (risk_pct * equity) / stop_distance_fraction
    if avg_stop_pct > 0:
        avg_notional = (risk_pct * equity) / avg_stop_pct
        avg_lev = avg_notional / equity
        max_lev = (risk_pct * equity) / float(stop_distance_pct.min()) / equity
    else:
        avg_notional = avg_lev = max_lev = 0.0

    # --- leverage table
    rows: list[LeverageRow] = []
    base_curve: np.ndarray | None = None
    for lev in LEVERAGE_LEVELS:
        values, row = _curve_at_leverage(r, risk_pct=risk_pct, leverage=lev, start=equity)
        rows.append(row)
        if lev == 1:
            base_curve = values

    curve = base_curve if base_curve is not None else np.asarray([equity])
    if len(curve) > curve_points:
        step = max(1, len(curve) // curve_points)
        curve = curve[::step]

    notes: list[str] = []
    if ci.lower < 0.5 and ci.point < 0.5:
        notes.append(
            "Win rate is below 50%: this strategy wins less often than it loses and "
            "depends on winners being larger than losers."
        )
    if metrics.expectancy_r <= 0:
        notes.append(
            "Expectancy is negative after costs. Leverage multiplies a loss, so no "
            "leverage setting makes this profitable."
        )
    if any(row.ruined for row in rows):
        first = next(row for row in rows if row.ruined)
        notes.append(
            f"At {first.leverage:g}x leverage a single trade wipes the account "
            f"(trade #{first.ruin_trade})."
        )

    # Compounding N trades at a positive expectancy produces exponential-looking
    # numbers that no one should read as a forecast. State this whenever the
    # result is large enough to be mistaken for one.
    best = max((abs(row.total_return_pct) for row in rows), default=0.0)
    compounding = ""
    if best > 100:
        compounding = (
            f"Returns above are COMPOUNDED across {int(r.size)} trades, so a modest "
            f"per-trade edge becomes a large percentage. That is arithmetic, not a "
            f"forecast: it assumes every trade fills at the modelled cost and that "
            f"the edge persists for all {int(r.size)} trades. Real trading degrades "
            f"as size grows, and drawdowns of the size shown above are usually "
            f"abandoned long before the curve recovers."
        )
        notes.append(compounding)

    # --- duration, in three senses
    runtime_ms = (time.perf_counter() - started) * 1000.0

    ts = trimmed["ts"].to_numpy(dtype="int64") if "ts" in trimmed.columns else np.array([])
    if ts.size >= 2:
        span_ms = int(ts.max() - ts.min())
        period_days = span_ms / 86_400_000.0
        period_start = pd.to_datetime(int(ts.min()), unit="ms", utc=True).strftime("%Y-%m-%d")
        period_end = pd.to_datetime(int(ts.max()), unit="ms", utc=True).strftime("%Y-%m-%d")
    else:
        period_days = 0.0
        period_start = period_end = ""

    # Convert bar counts to wall-clock duration. The engine reports bars_held, but
    # "12 bars" means very different things at 15m and 1D, so both are shown.
    bars_per_year = periods_per_year(interval_ms(timeframe))
    holding = (
        trades["bars_held"].to_numpy(dtype="float64") if "bars_held" in trades else np.array([])
    )
    holding = holding[np.isfinite(holding)]
    hours_per_bar = 8760.0 / bars_per_year if bars_per_year else 0.0
    if holding.size:
        avg_hold = float(holding.mean())
        med_hold = float(np.median(holding))
        max_hold = float(holding.max())
        min_hold = float(holding.min())
    else:
        avg_hold = med_hold = max_hold = min_hold = 0.0

    # --- buy-and-hold benchmark over the same selected period
    # Buy at the first selected bar's open, hold to the last close. Full
    # notional (that IS the benchmark: "just hold the asset"), no costs --
    # a single buy/hold has negligible friction vs hundreds of strategy
    # trades, and charging it the strategy's per-trade costs would flatter
    # the strategy. Same fund (equity) as the strategy result.
    bh_start = float(trimmed["open"].iloc[0]) if len(trimmed) else 0.0
    bh_end = float(trimmed["close"].iloc[-1]) if len(trimmed) else 0.0
    if bh_start > 0:
        bh_final = equity * (bh_end / bh_start)
        bh_ret = (bh_end / bh_start - 1.0) * 100.0
    else:
        bh_final = equity
        bh_ret = 0.0
    bh_profit = bh_final - equity

    trade_records = build_trade_records(
        trades,
        market=market,
        symbol=symbol,
        timeframe=timeframe,
        strategy=strategy,
        params=dict(candidate.strategy.params),
        equity=equity,
        risk_pct=risk_pct,
    )

    return BacktestReport(
        symbol=symbol,
        market=market,
        timeframe=timeframe,
        strategy=strategy,
        params=dict(candidate.strategy.params),
        bars=len(frame),
        trades=int(r.size),
        win_rate=ci.point,
        win_rate_lower=ci.lower,
        win_rate_upper=ci.upper,
        expectancy_r=float(metrics.expectancy_r),
        profit_factor=float(metrics.profit_factor),
        # Taken from the 1x leverage row, not from the engine, so that every
        # return figure on screen uses the same fixed-fractional model. The
        # engine's own equity assumes full-notional compounding and would show a
        # different (and incompatible) number under the same label.
        max_drawdown_pct=float(rows[0].max_drawdown_pct) if rows else 0.0,
        total_return_pct=float(rows[0].total_return_pct) if rows else 0.0,
        profit=float(rows[0].profit) if rows else 0.0,
        final_equity=float(rows[0].final_equity) if rows else equity,
        max_drawdown_amount=float(rows[0].max_drawdown_amount) if rows else 0.0,
        equity=equity,
        risk_pct=risk_pct,
        avg_stop_distance_pct=avg_stop_pct,
        avg_position_notional=avg_notional,
        avg_implied_leverage=avg_lev,
        max_implied_leverage=max_lev,
        tp_sl_ratio=float(candidate.risk.reward_risk),
        avg_win_r=float(metrics.avg_win_r),
        avg_loss_r=float(metrics.avg_loss_r),
        leverage=rows,
        equity_curve=[round(float(v), 2) for v in curve],
        notes=notes,
        compounding_warning=compounding,
        runtime_ms=runtime_ms,
        period_days=period_days,
        period_start=period_start,
        period_end=period_end,
        avg_holding_bars=avg_hold,
        avg_holding_hours=avg_hold * hours_per_bar,
        median_holding_bars=med_hold,
        max_holding_bars=max_hold,
        min_holding_bars=min_hold,
        bars_per_year=bars_per_year,
        bh_final_equity=float(bh_final),
        bh_profit=float(bh_profit),
        bh_return_pct=float(bh_ret),
        bh_start_price=float(bh_start),
        bh_end_price=float(bh_end),
        trade_records=trade_records,
        indicator_label=str(getattr(instance, "indicator_label", "") or ""),
        chart_frame=trimmed,
        chart_trades=trades.copy(),
    )
