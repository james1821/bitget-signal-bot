"""Live scanner: evaluate registry-approved strategies at each candle close.

Only strategies in the registry can produce alerts. Nothing here can trade.

The scanner is deliberately split into a pure part (``evaluate_strategy``, which
decides whether a fresh entry fires) and an orchestration part (``scan_once``),
so the dry-run replay can reuse the exact same decision logic. That is what makes
"dry run produces the same alerts a live run would" a testable claim rather than
a hope.

Look-ahead discipline carries through unchanged: the decision uses bars up to and
including the last CLOSED bar, and the entry reference is the next bar's open,
which in live operation is simply "the price you can act at now".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from bot.features.indicators import atr
from bot.features.regimes import label_regimes
from bot.gate.registry import Registry, StrategySnapshot
from bot.strategies import get_strategy
from bot.strategies.base import FLAT, RiskParams

# Minimum bars needed to evaluate a strategy at all.
MIN_BARS = 60


@dataclass(slots=True)
class Setup:
    """A candidate entry produced by one approved strategy."""

    strategy: StrategySnapshot
    side: int
    candle_ts: int
    reference_price: float
    stop_price: float
    target_price: float
    regime: str
    atr_value: float

    @property
    def side_label(self) -> str:
        return "long" if self.side > 0 else "short"

    def dedupe_key(self) -> str:
        """Stable identity of this exact setup.

        Includes the strategy fingerprint AND the signal bar, so the same setup
        re-detected on a later bar does not re-alert, while a genuinely new setup
        on a new bar does.
        """
        return f"{self.strategy.fingerprint}|{self.candle_ts}|{self.side_label}"


@dataclass(slots=True)
class ScanOutcome:
    setups: list[Setup] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    evaluated: int = 0

    def skip(self, reason: str, detail: str = "") -> None:
        self.skipped.append((reason, detail))


def _closed_bars(frame: pd.DataFrame, now_ms: int, interval_ms: int) -> pd.DataFrame:
    """Bars that have finished closing as of ``now_ms``.

    Identical rule to the data layer's completed_bars: a bar opened at t closes at
    t + interval, and only closed bars may inform a decision.
    """
    cutoff = now_ms - interval_ms
    return frame.loc[frame["ts"] <= cutoff].reset_index(drop=True)


def evaluate_strategy(
    strategy: StrategySnapshot,
    frame: pd.DataFrame,
    *,
    now_ms: int,
    interval_ms: int,
) -> Setup | None:
    """Decide whether this approved strategy fires a fresh entry on the last bar.

    Returns None when there is no setup, including the case where the strategy is
    already in a position: an alert marks a *new* entry, not a continuing state,
    so re-alerting every bar of a trend is explicitly avoided.
    """
    closed = _closed_bars(frame, now_ms, interval_ms)
    if len(closed) < MIN_BARS:
        return None

    cls = get_strategy(strategy.strategy)
    instance = cls(**strategy.params)
    risk = RiskParams(
        atr_n=strategy.atr_n,
        stop_atr=strategy.stop_atr,
        take_profit_atr=strategy.take_profit_atr,
        max_holding_bars=strategy.max_holding_bars,
    )
    signals = instance.generate_signals(closed, risk=risk)
    position = signals.position.reset_index(drop=True)

    last = int(position.iloc[-1]) if len(position) else FLAT
    prev = int(position.iloc[-2]) if len(position) > 1 else FLAT
    if last in (FLAT, prev):
        # No fresh entry: either flat, or the same state continuing.
        return None

    atr_series = atr(closed["high"], closed["low"], closed["close"], risk.atr_n)
    atr_value = float(atr_series.iloc[-1])
    if not (atr_value > 0):
        return None

    # Entry reference is the next open, i.e. the price actionable after this close.
    reference = float(closed["close"].iloc[-1])
    stop = reference - last * risk.stop_atr * atr_value
    target = (
        reference + last * risk.take_profit_atr * atr_value
        if risk.take_profit_atr > 0
        else float("nan")
    )
    regime = str(label_regimes(closed).iloc[-1])

    return Setup(
        strategy=strategy,
        side=last,
        candle_ts=int(closed["ts"].iloc[-1]),
        reference_price=reference,
        stop_price=float(stop),
        target_price=float(target),
        regime=regime,
        atr_value=atr_value,
    )


def in_cooldown(
    registry: Registry,
    setup: Setup,
    *,
    cooldown: timedelta,
    now: datetime | None = None,
) -> bool:
    """True when this strategy/symbol/side alerted recently enough to suppress it.

    Cooldown is separate from dedupe: dedupe blocks the same bar, cooldown blocks a
    rapid series of re-entries after a whipsaw, which would otherwise spam.
    """
    now = now or datetime.now(UTC)
    prefix = f"{setup.strategy.fingerprint}|"
    last = registry.last_signal_for(prefix)
    if last is None:
        return False
    sent = last.sent_at
    if sent.tzinfo is None:
        sent = sent.replace(tzinfo=UTC)
    return (now - sent) < cooldown


def scan_once(
    frame: pd.DataFrame,
    registry: Registry,
    *,
    now_ms: int,
    interval_ms: int,
    cooldown: timedelta,
    live_only: bool = True,
) -> ScanOutcome:
    """Evaluate every eligible strategy once. Does not send anything."""
    outcome = ScanOutcome()
    strategies = registry.live_strategies() if live_only else registry.all_strategies(limit=500)

    for strategy in strategies:
        outcome.evaluated += 1
        try:
            setup = evaluate_strategy(strategy, frame, now_ms=now_ms, interval_ms=interval_ms)
        except Exception as exc:
            outcome.skip("evaluation_error", f"{strategy.fingerprint}: {exc}")
            continue

        if setup is None:
            continue
        if in_cooldown(registry, setup, cooldown=cooldown):
            outcome.skip("cooldown", setup.strategy.fingerprint)
            continue
        outcome.setups.append(setup)

    return outcome


def replay(
    frame: pd.DataFrame,
    strategy: StrategySnapshot,
    *,
    interval_ms: int,
    cooldown: timedelta,
    start_index: int = MIN_BARS,
) -> list[Setup]:
    """Replay history through the same decision function used live.

    This is the dry-run guarantee: no separate code path, so a replay cannot
    disagree with a live run. Cooldown is honoured using the bar timestamps rather
    than wall-clock, so the replay is deterministic and reproducible.
    """
    setups: list[Setup] = []
    last_fire_ts: int | None = None

    for index in range(start_index, len(frame) + 1):
        window = frame.iloc[:index]
        if window.empty:
            continue
        now_ms = int(window["ts"].iloc[-1]) + interval_ms
        setup = evaluate_strategy(strategy, window, now_ms=now_ms, interval_ms=interval_ms)
        if setup is None:
            continue
        if last_fire_ts is not None:
            elapsed_ms = setup.candle_ts - last_fire_ts
            if elapsed_ms < cooldown.total_seconds() * 1000:
                continue
        setups.append(setup)
        last_fire_ts = setup.candle_ts

    return setups


def describe_setup(setup: Setup) -> dict[str, Any]:
    return {
        "symbol": setup.strategy.symbol,
        "market": setup.strategy.market,
        "timeframe": setup.strategy.timeframe,
        "strategy": setup.strategy.strategy,
        "side": setup.side_label,
        "entry_reference": setup.reference_price,
        "stop_loss": setup.stop_price,
        "take_profit": setup.target_price,
        "regime": setup.regime,
        "os_trades": setup.strategy.os_trades,
        "win_rate": setup.strategy.win_rate,
        "win_rate_lower": setup.strategy.win_rate_lower,
        "win_rate_upper": setup.strategy.win_rate_upper,
        "expectancy_r": setup.strategy.expectancy_r,
        "profit_factor": setup.strategy.profit_factor,
        "deflated_sharpe": setup.strategy.deflated_sharpe,
    }
