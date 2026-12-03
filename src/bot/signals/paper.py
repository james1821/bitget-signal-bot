"""Paper-trade tracking.

Every alert is tracked to its outcome using later candles: did price hit the
target, hit the stop, or expire by timeout? This is the only mechanism that can
detect the thing that matters most after deployment: a strategy whose live
behaviour no longer resembles the backtest it was approved on.

Conservative rules, consistent with the backtester:
- stop and target are checked against the bar's high/low, never the close
- when one bar contains both levels the STOP is assumed to have hit first, so
  reported live results are pessimistic rather than flattering
- a gap through a level fills at the open, so a loss can exceed 1R
- an alert whose data simply stops being available is left open, not guessed
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd
from sqlalchemy import select

from bot.backtest.data import load_frame
from bot.gate.models import Signal, session_scope
from bot.gate.registry import Registry, SignalSnapshot

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Outcome:
    signal_id: int
    outcome: str  # target | stop | timeout | open
    outcome_ts: int | None
    outcome_price: float | None
    r_multiple: float | None
    bars_held: int


def resolve_outcome(
    signal: SignalSnapshot,
    frame: pd.DataFrame,
    *,
    max_holding_bars: int,
) -> Outcome:
    """Determine what a single alert did, using only bars after it fired.

    Bars are considered strictly after ``candle_ts``: the alert was produced from
    that close, so it cannot be resolved by the same bar.
    """
    later = frame.loc[frame["ts"] > signal.candle_ts].reset_index(drop=True)
    if later.empty:
        return Outcome(signal.id, "open", None, None, None, 0)

    side = 1 if signal.side == "long" else -1
    entry = float(signal.entry_price)
    stop = float(signal.stop_price)
    target = float(signal.target_price)
    risk = abs(entry - stop)
    if risk <= 0:
        return Outcome(signal.id, "open", None, None, None, 0)

    window = later.iloc[: max(int(max_holding_bars), 1)]

    for offset, bar in enumerate(window.itertuples(index=False)):
        open_ = float(bar.open)
        high = float(bar.high)
        low = float(bar.low)

        if side > 0:
            gap_stop = open_ <= stop
            hit_stop = low <= stop
            gap_target = open_ >= target
            hit_target = high >= target
        else:
            gap_stop = open_ >= stop
            hit_stop = high >= stop
            gap_target = open_ <= target
            hit_target = low <= target

        # Stop first: the pessimistic assumption, matching the backtester.
        if gap_stop or hit_stop:
            price = open_ if gap_stop else stop
            r = side * (price - entry) / risk
            return Outcome(signal.id, "stop", int(bar.ts), price, r, offset + 1)
        if gap_target or hit_target:
            price = open_ if gap_target else target
            r = side * (price - entry) / risk
            return Outcome(signal.id, "target", int(bar.ts), price, r, offset + 1)

    last = window.iloc[-1]
    price = float(last.close)
    r = side * (price - entry) / risk
    return Outcome(signal.id, "timeout", int(last.ts), price, r, len(window))


def update_outcomes(
    registry: Registry,
    *,
    data_root,
    max_holding_bars: int = 48,
    limit: int = 500,
) -> dict[str, int]:
    """Resolve every open signal that has enough subsequent data."""
    counts: dict[str, int] = {}
    open_signals = [s for s in registry.recent_signals(limit=limit) if s.outcome == "open"]
    if not open_signals:
        return counts

    frames: dict[tuple[str, str, str], pd.DataFrame] = {}
    with session_scope(registry.engine) as session:
        for snapshot in open_signals:
            key = (snapshot.market, snapshot.symbol, snapshot.timeframe)
            if key not in frames:
                try:
                    frames[key] = load_frame(data_root, *key)
                except Exception as exc:
                    logger.warning("cannot load %s: %s", key, exc)
                    frames[key] = pd.DataFrame()
            frame = frames[key]
            if frame.empty:
                continue

            outcome = resolve_outcome(snapshot, frame, max_holding_bars=max_holding_bars)
            if outcome.outcome == "open":
                continue

            row = session.get(Signal, snapshot.id)
            if row is None:
                continue
            row.outcome = outcome.outcome
            row.outcome_ts = outcome.outcome_ts
            row.outcome_price = outcome.outcome_price
            row.outcome_r = outcome.r_multiple
            counts[outcome.outcome] = counts.get(outcome.outcome, 0) + 1

    return counts


@dataclass(slots=True)
class LivePerformance:
    strategy_fingerprint: str
    symbol: str
    timeframe: str
    closed: int
    wins: int
    live_win_rate: float
    live_expectancy_r: float
    backtest_win_rate: float
    backtest_lower: float
    verdict: str  # ok | drift | insufficient

    def as_row(self) -> dict[str, object]:
        return {
            "fingerprint": self.strategy_fingerprint,
            "symbol": self.symbol,
            "tf": self.timeframe,
            "closed": self.closed,
            "live_win%": round(self.live_win_rate * 100, 1),
            "backtest_win%": round(self.backtest_win_rate * 100, 1),
            "backtest_lo%": round(self.backtest_lower * 100, 1),
            "live_exp_R": round(self.live_expectancy_r, 3),
            "verdict": self.verdict,
        }


def weekly_report(
    registry: Registry,
    *,
    min_closed_trades: int = 20,
) -> list[LivePerformance]:
    """Compare realised live outcomes against each strategy's approved estimate.

    A strategy is flagged `drift` when its live win rate falls below the
    *lower* bound of its own backtest confidence interval, on a large enough
    sample to be meaningful. Small samples are reported as `insufficient` rather
    than acted on, because a 3-trade losing streak is not evidence of decay.
    """
    rows: list[LivePerformance] = []
    lookups = {}
    for strategy in registry.all_strategies(limit=500):
        lookups[strategy.id] = strategy

    for strategy_id, strategy in lookups.items():
        signals = [s for s in registry.recent_signals(limit=2000) if s.strategy_id == strategy_id]
        closed = [s for s in signals if s.outcome in {"target", "stop", "timeout"}]
        if not closed:
            continue

        resolved = _closed_outcomes(registry, strategy_id, closed)
        if not resolved:
            continue

        wins = sum(1 for r in resolved if r > 0)
        n = len(resolved)
        live_rate = wins / n
        live_exp = float(sum(resolved) / n)

        if n < min_closed_trades:
            verdict = "insufficient"
        elif live_rate < strategy.win_rate_lower:
            verdict = "drift"
        else:
            verdict = "ok"

        rows.append(
            LivePerformance(
                strategy_fingerprint=strategy.fingerprint,
                symbol=strategy.symbol,
                timeframe=strategy.timeframe,
                closed=n,
                wins=wins,
                live_win_rate=live_rate,
                live_expectancy_r=live_exp,
                backtest_win_rate=strategy.win_rate,
                backtest_lower=strategy.win_rate_lower,
                verdict=verdict,
            )
        )
    return rows


def _closed_outcomes(
    registry: Registry, strategy_id: int, signals: list[SignalSnapshot]
) -> list[float]:
    """Pull realised R-multiples for one strategy's closed signals."""
    ids = [s.id for s in signals]
    if not ids:
        return []
    with session_scope(registry.engine) as session:
        rows = session.scalars(select(Signal).where(Signal.id.in_(ids))).all()
        return [float(r.outcome_r) for r in rows if r.outcome_r is not None]


def auto_disable_drifted(registry: Registry, report: list[LivePerformance]) -> list[str]:
    """Disable strategies whose live performance has demonstrably broken down.

    Only `drift` rows are disabled: `insufficient` is explicitly left alone,
    because disabling on small samples would churn the registry without evidence.
    """
    disabled: list[str] = []
    for row in report:
        if row.verdict != "drift":
            continue
        reason = (
            f"live win rate {row.live_win_rate:.1%} on {row.closed} trades is below the "
            f"backtest lower bound {row.backtest_lower:.1%}"
        )
        if registry.disable(row.strategy_fingerprint, reason):
            disabled.append(row.strategy_fingerprint)
    return disabled


def utcnow() -> datetime:
    return datetime.now(UTC)


def expiry_horizon(max_holding_bars: int, interval_ms: int) -> timedelta:
    """How long after an alert we stop waiting for an outcome."""
    return timedelta(milliseconds=max_holding_bars * interval_ms)
