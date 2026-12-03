"""Registry persistence: register decisions, expire stale rows, query what is live."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select

from bot.gate.gate import GateDecision, Verdict
from bot.gate.models import Signal, ValidatedStrategy, init_db, make_engine, session_scope, utcnow
from bot.validation.pipeline import ValidationReport

DEFAULT_VALIDITY = timedelta(days=14)


def fingerprint(
    market: str, symbol: str, timeframe: str, strategy: str, params: dict[str, Any]
) -> str:
    rendered = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{market}|{symbol}|{timeframe}|{strategy}|{rendered}"


@dataclass(slots=True)
class RegistryConfig:
    url: str = "sqlite:///data/registry.sqlite"
    validity: timedelta = DEFAULT_VALIDITY


@dataclass(slots=True)
class StrategySnapshot:
    """Detached, plain copy of a registry row.

    ORM instances cannot be safely read after their session closes (SQLAlchemy
    raises DetachedInstanceError on lazy attribute refresh), so everything the CLI
    and scanner need is copied into this immutable record at query time.
    """

    id: int
    market: str
    symbol: str
    timeframe: str
    strategy: str
    fingerprint: str
    status: str
    params: dict[str, Any]

    os_trades: int
    win_rate: float
    win_rate_lower: float
    win_rate_upper: float
    expectancy_r: float
    profit_factor: float
    profit_factor_lower: float
    max_drawdown_pct: float
    deflated_sharpe: float
    regimes_positive: int
    current_regime: str
    trials: int
    history_days: float

    stop_atr: float
    take_profit_atr: float
    max_holding_bars: int
    atr_n: int

    valid_until: datetime
    notes: str

    @property
    def is_live(self) -> bool:
        """Approved and not yet expired. A property, matching the ORM model.

        Deliberately not a method: a caller writing ``if row.is_live`` must get a
        boolean, not a truthy bound method.
        """
        if self.status != "approved":
            return False
        until = self.valid_until
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
        return until > utcnow()


def _snapshot(row: ValidatedStrategy) -> StrategySnapshot:
    try:
        params = json.loads(row.params_json) if row.params_json else {}
    except ValueError:
        params = {}
    return StrategySnapshot(
        id=row.id,
        market=row.market,
        symbol=row.symbol,
        timeframe=row.timeframe,
        strategy=row.strategy,
        fingerprint=row.fingerprint,
        status=row.status,
        params=params,
        os_trades=row.os_trades,
        win_rate=row.win_rate,
        win_rate_lower=row.win_rate_lower,
        win_rate_upper=row.win_rate_upper,
        expectancy_r=row.expectancy_r,
        profit_factor=row.profit_factor,
        profit_factor_lower=row.profit_factor_lower,
        max_drawdown_pct=row.max_drawdown_pct,
        deflated_sharpe=row.deflated_sharpe,
        regimes_positive=row.regimes_positive,
        current_regime=row.current_regime,
        trials=row.trials,
        history_days=row.history_days,
        stop_atr=row.stop_atr,
        take_profit_atr=row.take_profit_atr,
        max_holding_bars=row.max_holding_bars,
        atr_n=row.atr_n,
        valid_until=row.valid_until,
        notes=row.notes or "",
    )


@dataclass(slots=True)
class SignalSnapshot:
    """Detached copy of a signal row."""

    id: int
    strategy_id: int
    market: str
    symbol: str
    timeframe: str
    side: str
    candle_ts: int
    entry_price: float
    stop_price: float
    target_price: float
    dedupe_key: str
    sent_at: datetime
    dry_run: bool
    delivered: bool
    outcome: str


def _signal_snapshot(row: Signal) -> SignalSnapshot:
    return SignalSnapshot(
        id=row.id,
        strategy_id=row.strategy_id,
        market=row.market,
        symbol=row.symbol,
        timeframe=row.timeframe,
        side=row.side,
        candle_ts=row.candle_ts,
        entry_price=row.entry_price,
        stop_price=row.stop_price,
        target_price=row.target_price,
        dedupe_key=row.dedupe_key,
        sent_at=row.sent_at,
        dry_run=row.dry_run,
        delivered=row.delivered,
        outcome=row.outcome,
    )


class Registry:
    """Thin, explicit wrapper over the SQLite registry.

    All public methods return ``StrategySnapshot`` / ``SignalSnapshot`` plain
    records, never ORM instances, so callers can use them after the session ends.
    """

    def __init__(
        self, url: str = "sqlite:///data/registry.sqlite", validity: timedelta = DEFAULT_VALIDITY
    ):
        self.engine = make_engine(url)
        init_db(self.engine)
        self.validity = validity

    # ---------------------------------------------------------------- writes

    def register(
        self,
        report: ValidationReport,
        decision: GateDecision,
        *,
        strategy: str,
        params: dict[str, Any],
        stop_atr: float,
        take_profit_atr: float,
        max_holding_bars: int,
        atr_n: int,
        history_days: float,
        validity: timedelta | None = None,
    ) -> StrategySnapshot:
        """Insert or update the registry row for one validated strategy.

        A failed decision is still recorded with ``status='rejected'`` so the
        reason is auditable later; it simply never becomes live.
        """
        fp = fingerprint(report.market, report.symbol, report.interval, strategy, params)
        now = utcnow()
        until = now + (validity or self.validity)
        status = "approved" if decision.verdict is Verdict.PASS else decision.verdict.value

        with session_scope(self.engine) as session:
            row = session.scalar(
                select(ValidatedStrategy).where(ValidatedStrategy.fingerprint == fp)
            )
            if row is None:
                row = ValidatedStrategy(fingerprint=fp)
                session.add(row)

            row.market = report.market
            row.symbol = report.symbol
            row.timeframe = report.interval
            row.strategy = strategy
            row.params_json = json.dumps(params, sort_keys=True)
            row.status = status

            row.os_trades = int(report.metrics["trades"])
            row.win_rate = float(report.metrics["win_rate"])
            row.win_rate_lower = float(report.win_rate_ci.lower)
            row.win_rate_upper = float(report.win_rate_ci.upper)
            row.expectancy_r = float(report.metrics["expectancy_r"])
            row.profit_factor = float(report.metrics["profit_factor"])
            row.profit_factor_lower = float(report.profit_factor_ci.lower)
            row.max_drawdown_pct = float(report.metrics["max_dd_pct"])
            row.deflated_sharpe = float(report.dsr)
            row.regimes_positive = int(report.regimes.positive_regimes)
            row.current_regime = report.regimes.current_regime
            row.trials = int(report.oos.trials)
            row.history_days = float(history_days)

            row.stop_atr = float(stop_atr)
            row.take_profit_atr = float(take_profit_atr)
            row.max_holding_bars = int(max_holding_bars)
            row.atr_n = int(atr_n)

            row.validated_at = now
            row.valid_until = until
            row.notes = decision.reason_summary()
            session.flush()
            return _snapshot(row)

    def expire_stale(self) -> int:
        """Mark approved rows whose validity has lapsed. Returns how many changed."""
        changed = 0
        now = utcnow()
        with session_scope(self.engine) as session:
            rows = session.scalars(
                select(ValidatedStrategy).where(ValidatedStrategy.status == "approved")
            ).all()
            for row in rows:
                until = row.valid_until
                if until.tzinfo is None:
                    until = until.replace(tzinfo=UTC)
                if until <= now:
                    row.status = "expired"
                    changed += 1
        return changed

    def disable(self, fp: str, reason: str = "") -> bool:
        """Manually disable a strategy (used when live performance drifts)."""
        with session_scope(self.engine) as session:
            row = session.scalar(
                select(ValidatedStrategy).where(ValidatedStrategy.fingerprint == fp)
            )
            if row is None:
                return False
            row.status = "disabled"
            if reason:
                row.notes = (row.notes + f" | disabled: {reason}").strip(" |")
            return True

    # ----------------------------------------------------------------- reads

    def live_strategies(self) -> list[StrategySnapshot]:
        """Approved AND unexpired rows, i.e. everything the scanner may use."""
        now = utcnow()
        with session_scope(self.engine) as session:
            rows = session.scalars(
                select(ValidatedStrategy).where(
                    ValidatedStrategy.status == "approved",
                    ValidatedStrategy.valid_until > now,
                )
            ).all()
            return [_snapshot(row) for row in rows]

    def all_strategies(self, limit: int = 200) -> list[StrategySnapshot]:
        with session_scope(self.engine) as session:
            rows = session.scalars(
                select(ValidatedStrategy)
                .order_by(ValidatedStrategy.validated_at.desc())
                .limit(limit)
            ).all()
            return [_snapshot(row) for row in rows]

    def counts_by_status(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in self.all_strategies(limit=10_000):
            out[row.status] = out.get(row.status, 0) + 1
        return out

    def record_signal(
        self,
        strategy_id: int,
        *,
        market: str,
        symbol: str,
        timeframe: str,
        side: str,
        candle_ts: int,
        entry_price: float,
        stop_price: float,
        target_price: float,
        dedupe_key: str,
        dry_run: bool,
        delivered: bool,
    ) -> SignalSnapshot | None:
        """Insert a signal row, returning None when the dedupe key already exists."""
        with session_scope(self.engine) as session:
            existing = session.scalar(select(Signal).where(Signal.dedupe_key == dedupe_key))
            if existing is not None:
                return None
            row = Signal(
                strategy_id=strategy_id,
                market=market,
                symbol=symbol,
                timeframe=timeframe,
                side=side,
                candle_ts=candle_ts,
                entry_price=entry_price,
                stop_price=stop_price,
                target_price=target_price,
                dedupe_key=dedupe_key,
                dry_run=dry_run,
                delivered=delivered,
            )
            session.add(row)
            session.flush()
            return _signal_snapshot(row)

    def recent_signals(self, limit: int = 20) -> list[SignalSnapshot]:
        with session_scope(self.engine) as session:
            rows = session.scalars(
                select(Signal).order_by(Signal.sent_at.desc()).limit(limit)
            ).all()
            return [_signal_snapshot(row) for row in rows]

    def last_signal_for(self, dedupe_prefix: str) -> SignalSnapshot | None:
        """Most recent signal matching a prefix, used for cooldown checks."""
        with session_scope(self.engine) as session:
            row = session.scalar(
                select(Signal)
                .where(Signal.dedupe_key.like(f"{dedupe_prefix}%"))
                .order_by(Signal.sent_at.desc())
                .limit(1)
            )
            return _signal_snapshot(row) if row is not None else None


def now_utc() -> datetime:
    return datetime.now(UTC)
