"""SQLAlchemy models for the validated-strategy registry.

The registry is the single source of truth for what the live scanner may alert
on. Only rows with ``status == 'approved'`` and an unexpired ``valid_until`` are
eligible. A strategy that has gone stale stops alerting without anyone having to
remember to disable it, which is the failure mode that matters in production.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class ValidatedStrategy(Base):
    """One gate-approved (symbol, timeframe, strategy, params) combination."""

    __tablename__ = "validated_strategies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    market: Mapped[str] = mapped_column(String(24), index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    timeframe: Mapped[str] = mapped_column(String(8), index=True)
    strategy: Mapped[str] = mapped_column(String(48), index=True)
    params_json: Mapped[str] = mapped_column(Text)

    # Identity used for dedupe: market|symbol|tf|strategy|params
    fingerprint: Mapped[str] = mapped_column(String(255), unique=True, index=True)

    status: Mapped[str] = mapped_column(String(16), default="approved", index=True)

    # Statistics the alert message quotes. Stored, not recomputed at send time,
    # so an alert can never claim a number different from what was validated.
    os_trades: Mapped[int] = mapped_column(Integer, default=0)
    win_rate: Mapped[float] = mapped_column(Float, default=0.0)
    win_rate_lower: Mapped[float] = mapped_column(Float, default=0.0)
    win_rate_upper: Mapped[float] = mapped_column(Float, default=0.0)
    expectancy_r: Mapped[float] = mapped_column(Float, default=0.0)
    profit_factor: Mapped[float] = mapped_column(Float, default=0.0)
    profit_factor_lower: Mapped[float] = mapped_column(Float, default=0.0)
    max_drawdown_pct: Mapped[float] = mapped_column(Float, default=0.0)
    deflated_sharpe: Mapped[float] = mapped_column(Float, default=0.0)
    regimes_positive: Mapped[int] = mapped_column(Integer, default=0)
    current_regime: Mapped[str] = mapped_column(String(16), default="")
    trials: Mapped[int] = mapped_column(Integer, default=0)
    history_days: Mapped[float] = mapped_column(Float, default=0.0)

    # Stop/target multiples so a live alert can place levels identically to the
    # backtest rather than re-deriving them differently.
    stop_atr: Mapped[float] = mapped_column(Float, default=2.0)
    take_profit_atr: Mapped[float] = mapped_column(Float, default=4.0)
    max_holding_bars: Mapped[int] = mapped_column(Integer, default=48)
    atr_n: Mapped[int] = mapped_column(Integer, default=14)

    validated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    valid_until: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    notes: Mapped[str] = mapped_column(Text, default="")

    signals: Mapped[list[Signal]] = relationship(back_populates="strategy")

    @property
    def is_live(self) -> bool:
        """Whether this row may currently produce alerts."""
        if self.status != "approved":
            return False
        until = self.valid_until
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
        return until > utcnow()

    def __repr__(self) -> str:
        return (
            f"ValidatedStrategy({self.market}/{self.symbol} {self.timeframe} "
            f"{self.strategy}, status={self.status})"
        )


class Signal(Base):
    """Every alert emitted, so dedupe, cooldown and review all have a record."""

    __tablename__ = "signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    strategy_id: Mapped[int] = mapped_column(ForeignKey("validated_strategies.id"), index=True)

    market: Mapped[str] = mapped_column(String(24))
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    timeframe: Mapped[str] = mapped_column(String(8))
    side: Mapped[str] = mapped_column(String(8))  # long / short

    candle_ts: Mapped[int] = mapped_column(Integer, index=True)
    entry_price: Mapped[float] = mapped_column(Float)
    stop_price: Mapped[float] = mapped_column(Float)
    target_price: Mapped[float] = mapped_column(Float)

    # Dedupe key: same setup on the same bar must not alert twice.
    dedupe_key: Mapped[str] = mapped_column(String(255), unique=True, index=True)

    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    dry_run: Mapped[bool] = mapped_column(default=False)
    delivered: Mapped[bool] = mapped_column(default=False)

    # Paper-trade tracking (Phase 6).
    outcome: Mapped[str] = mapped_column(String(16), default="open", index=True)
    outcome_ts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    outcome_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    outcome_r: Mapped[float | None] = mapped_column(Float, nullable=True)

    strategy: Mapped[ValidatedStrategy] = relationship(back_populates="signals")


def make_engine(url: str = "sqlite:///data/registry.sqlite"):
    """Create an engine with the pragmas SQLite needs for concurrent readers."""
    engine = create_engine(url, future=True)
    if url.startswith("sqlite"):
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
    return engine


def init_db(engine) -> None:
    Base.metadata.create_all(engine)


def session_scope(engine):
    """Context manager yielding a Session that commits or rolls back."""
    from contextlib import contextmanager

    @contextmanager
    def _scope():
        session = Session(engine)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    return _scope()
