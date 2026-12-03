"""Paper-trade tracking, live-vs-backtest drift detection and scheduling.

The drift tests matter most: this is the mechanism that stops a strategy whose
live behaviour has decayed from quietly continuing to produce alerts. Equally
important is what it must NOT do: disable a strategy on a 3-trade losing streak.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from apscheduler.triggers.cron import CronTrigger

from bot.gate.models import Signal, ValidatedStrategy, session_scope, utcnow
from bot.gate.registry import Registry, StrategySnapshot
from bot.signals.paper import (
    auto_disable_drifted,
    expiry_horizon,
    resolve_outcome,
    update_outcomes,
    weekly_report,
)
from bot.signals.scheduler import (
    build_scheduler,
    describe_schedule,
    next_run_preview,
    timeframe_trigger,
)
from conftest import DAY_MS, make_frame

INTERVAL_MS = DAY_MS


def _snapshot(**overrides) -> StrategySnapshot:
    base = dict(
        id=1,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        fingerprint="SPOT|BTCUSDT|1D|ema_cross|fast=8,slow=21",
        status="approved",
        params={"fast": 8, "slow": 21},
        os_trades=150,
        win_rate=0.72,
        win_rate_lower=0.66,
        win_rate_upper=0.83,
        expectancy_r=0.25,
        profit_factor=1.8,
        profit_factor_lower=1.5,
        max_drawdown_pct=8.0,
        deflated_sharpe=0.97,
        regimes_positive=2,
        current_regime="bull",
        trials=60,
        history_days=2000.0,
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=10,
        atr_n=14,
        valid_until=datetime.now(UTC) + timedelta(days=7),
        notes="",
    )
    base.update(overrides)
    return StrategySnapshot(**base)


def _signal(**overrides) -> object:
    from bot.gate.registry import SignalSnapshot

    base = dict(
        id=1,
        strategy_id=1,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        side="long",
        candle_ts=1_700_000_000_000,
        entry_price=100.0,
        stop_price=98.0,
        target_price=104.0,
        dedupe_key="k",
        sent_at=datetime.now(UTC),
        dry_run=True,
        delivered=False,
        outcome="open",
    )
    base.update(overrides)
    return SignalSnapshot(**base)


def _registered(registry: Registry, **overrides) -> StrategySnapshot:
    snap = _snapshot(**overrides)
    with session_scope(registry.engine) as session:
        session.add(
            ValidatedStrategy(
                market=snap.market,
                symbol=snap.symbol,
                timeframe=snap.timeframe,
                strategy=snap.strategy,
                params_json='{"fast": 8, "slow": 21}',
                fingerprint=snap.fingerprint,
                status="approved",
                os_trades=snap.os_trades,
                win_rate=snap.win_rate,
                win_rate_lower=snap.win_rate_lower,
                win_rate_upper=snap.win_rate_upper,
                expectancy_r=snap.expectancy_r,
                profit_factor=snap.profit_factor,
                profit_factor_lower=snap.profit_factor_lower,
                max_drawdown_pct=snap.max_drawdown_pct,
                deflated_sharpe=snap.deflated_sharpe,
                regimes_positive=snap.regimes_positive,
                current_regime=snap.current_regime,
                trials=snap.trials,
                history_days=snap.history_days,
                stop_atr=snap.stop_atr,
                take_profit_atr=snap.take_profit_atr,
                max_holding_bars=snap.max_holding_bars,
                atr_n=snap.atr_n,
                validated_at=utcnow(),
                valid_until=snap.valid_until,
                notes="",
            )
        )
        session.flush()
    return registry.live_strategies()[0]


# ------------------------------------------------------------- outcomes


def test_target_hit_is_resolved_as_a_win() -> None:
    # The bar OPENS below the target and trades through it, so the fill is at the
    # target (2R), not at a gapped open.
    frame = make_frame(
        [100.0, 100.0, 104.5],
        highs=[100.0, 100.5, 106.0],
        lows=[100.0, 99.5, 100.0],
        opens=[100.0, 100.0, 101.0],
    )
    signal = _signal(candle_ts=int(frame["ts"].iloc[0]))
    outcome = resolve_outcome(signal, frame, max_holding_bars=10)
    assert outcome.outcome == "target"
    assert outcome.r_multiple == pytest.approx(2.0)


def test_stop_hit_is_resolved_as_a_loss() -> None:
    # Opens above the stop and trades through it: fill at the stop, i.e. exactly 1R.
    frame = make_frame(
        [100.0, 100.0, 97.0],
        highs=[100.0, 100.5, 100.0],
        lows=[100.0, 99.5, 96.5],
        opens=[100.0, 100.0, 99.0],
    )
    signal = _signal(candle_ts=int(frame["ts"].iloc[0]))
    outcome = resolve_outcome(signal, frame, max_holding_bars=10)
    assert outcome.outcome == "stop"
    assert outcome.r_multiple == pytest.approx(-1.0)


def test_stop_wins_when_one_bar_contains_both_levels() -> None:
    """Pessimistic rule, matching the backtester."""
    frame = make_frame(
        [100.0, 100.0, 100.0],
        highs=[100.0, 100.5, 200.0],  # contains the target
        lows=[100.0, 99.5, 50.0],  # also contains the stop
    )
    signal = _signal(candle_ts=int(frame["ts"].iloc[0]))
    outcome = resolve_outcome(signal, frame, max_holding_bars=10)
    assert outcome.outcome == "stop"


def test_timeout_reports_the_close_and_marks_it_closed() -> None:
    closes = [100.0] * 8
    frame = make_frame(closes, highs=[100.2] * 8, lows=[99.8] * 8)
    signal = _signal(candle_ts=int(frame["ts"].iloc[0]))
    outcome = resolve_outcome(signal, frame, max_holding_bars=3)
    assert outcome.outcome == "timeout"
    assert outcome.r_multiple is not None and abs(outcome.r_multiple) < 1.0


def test_no_later_data_leaves_the_signal_open() -> None:
    frame = make_frame([100.0, 100.0])
    signal = _signal(candle_ts=int(frame["ts"].iloc[-1]))
    outcome = resolve_outcome(signal, frame, max_holding_bars=10)
    assert outcome.outcome == "open"


def test_short_outcomes_are_mirrored() -> None:
    # A short's stop is ABOVE entry and its target BELOW, so the levels are
    # mirrored from the long case: 102 stop, 96 target on a 100 entry.
    frame = make_frame(
        [100.0, 100.0, 95.0],
        highs=[100.0, 100.5, 100.0],
        lows=[100.0, 99.5, 94.0],
        opens=[100.0, 100.0, 99.0],
    )
    signal = _signal(
        side="short",
        candle_ts=int(frame["ts"].iloc[0]),
        stop_price=102.0,
        target_price=96.0,
    )
    outcome = resolve_outcome(signal, frame, max_holding_bars=10)
    assert outcome.outcome == "target"
    assert outcome.r_multiple == pytest.approx(2.0)


def test_outcomes_are_persisted(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    snap = _registered(registry)
    frame = make_frame(
        [100.0, 100.0, 105.0],
        highs=[100.0, 100.5, 106.0],
        lows=[100.0, 99.5, 100.0],
    )
    registry.record_signal(
        snap.id,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        side="long",
        candle_ts=int(frame["ts"].iloc[0]),
        entry_price=100.0,
        stop_price=98.0,
        target_price=104.0,
        dedupe_key="probe",
        dry_run=True,
        delivered=False,
    )

    # Write the frame to a temporary data root so update_outcomes can load it.
    from bot.data import storage

    root = tmp_path / "ohlcv"
    storage.write_frame(storage.store_path(root, "SPOT", "BTCUSDT", "1D"), frame)

    counts = update_outcomes(registry, data_root=root, max_holding_bars=10)
    assert counts.get("target") == 1
    assert registry.recent_signals()[0].outcome == "target"


# --------------------------------------------------------------- drift


def test_drift_is_flagged_when_live_rate_breaks_the_lower_bound(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    snap = _registered(registry, win_rate=0.72, win_rate_lower=0.66)

    # 25 closed losing trades: far below the 66% lower bound.
    with session_scope(registry.engine) as session:
        for index in range(25):
            session.add(
                Signal(
                    strategy_id=snap.id,
                    market="SPOT",
                    symbol="BTCUSDT",
                    timeframe="1D",
                    side="long",
                    candle_ts=index,
                    entry_price=100.0,
                    stop_price=98.0,
                    target_price=104.0,
                    dedupe_key=f"d{index}",
                    outcome="stop",
                    outcome_r=-1.0,
                )
            )

    report = weekly_report(registry, min_closed_trades=20)
    assert len(report) == 1
    assert report[0].verdict == "drift"
    assert report[0].closed == 25


def test_small_sample_is_insufficient_not_drift(tmp_path) -> None:
    """A 3-trade losing streak must not disable a validated strategy."""
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    snap = _registered(registry)
    with session_scope(registry.engine) as session:
        for index in range(3):
            session.add(
                Signal(
                    strategy_id=snap.id,
                    market="SPOT",
                    symbol="BTCUSDT",
                    timeframe="1D",
                    side="long",
                    candle_ts=index,
                    entry_price=100.0,
                    stop_price=98.0,
                    target_price=104.0,
                    dedupe_key=f"s{index}",
                    outcome="stop",
                    outcome_r=-1.0,
                )
            )
    report = weekly_report(registry, min_closed_trades=20)
    assert report[0].verdict == "insufficient"
    assert auto_disable_drifted(registry, report) == []
    assert len(registry.live_strategies()) == 1


def test_performing_strategy_is_ok(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    snap = _registered(registry, win_rate=0.70, win_rate_lower=0.60)
    with session_scope(registry.engine) as session:
        for index in range(30):
            win = index % 10 != 0  # 27/30 = 90%
            session.add(
                Signal(
                    strategy_id=snap.id,
                    market="SPOT",
                    symbol="BTCUSDT",
                    timeframe="1D",
                    side="long",
                    candle_ts=index,
                    entry_price=100.0,
                    stop_price=98.0,
                    target_price=104.0,
                    dedupe_key=f"o{index}",
                    outcome="target" if win else "stop",
                    outcome_r=2.0 if win else -1.0,
                )
            )
    report = weekly_report(registry, min_closed_trades=20)
    assert report[0].verdict == "ok"


def test_drifted_strategy_is_auto_disabled(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    snap = _registered(registry, win_rate_lower=0.66)
    with session_scope(registry.engine) as session:
        for index in range(30):
            session.add(
                Signal(
                    strategy_id=snap.id,
                    market="SPOT",
                    symbol="BTCUSDT",
                    timeframe="1D",
                    side="long",
                    candle_ts=index,
                    entry_price=100.0,
                    stop_price=98.0,
                    target_price=104.0,
                    dedupe_key=f"x{index}",
                    outcome="stop",
                    outcome_r=-1.0,
                )
            )
    report = weekly_report(registry, min_closed_trades=20)
    disabled = auto_disable_drifted(registry, report)
    assert disabled == [snap.fingerprint]
    assert registry.live_strategies() == []


# ------------------------------------------------------------ scheduler


@pytest.mark.parametrize("timeframe", ["1H", "4H", "1D"])
def test_each_timeframe_has_a_candle_close_trigger(timeframe: str) -> None:
    trigger = timeframe_trigger(timeframe)
    assert isinstance(trigger, CronTrigger)


def test_unknown_timeframe_is_rejected() -> None:
    with pytest.raises(ValueError):
        timeframe_trigger("6H")


def test_scheduler_registers_one_scan_job_per_timeframe() -> None:
    calls: list[str] = []

    def scan_job(timeframe: str) -> None:
        calls.append(timeframe)

    scheduler = build_scheduler(
        timeframes=["1D", "4H"], scan_job=scan_job, maintenance_job=lambda: None
    )
    ids = {job.id for job in scheduler.get_jobs()}
    assert {"scan_1D", "scan_4H", "maintenance"}.issubset(ids)
    # Never started, so shutdown would raise SchedulerNotRunningError.


def test_schedule_is_described_for_operators() -> None:
    described = describe_schedule(["1D"])
    assert any(job.name == "scan_1D" for job in described)
    assert any(job.name == "maintenance" for job in described)


def test_next_run_preview_returns_a_time() -> None:
    preview = next_run_preview(["1D"])
    assert preview and preview[0][0] == "1D"
    assert preview[0][1] != "unknown"


def test_expiry_horizon_matches_holding_period() -> None:
    assert expiry_horizon(10, INTERVAL_MS) == timedelta(days=10)
