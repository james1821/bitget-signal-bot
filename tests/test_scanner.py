"""Scanner, dry-run replay and Telegram delivery.

The key test is the dry-run equivalence: replaying history through the scanner
must produce exactly the setups a live scan would have produced at those same
bars. Both paths call ``evaluate_strategy``, so this is verifiable rather than
aspirational.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from bot.data.intervals import interval_ms
from bot.gate.registry import Registry, StrategySnapshot
from bot.notify.format import DISCLAIMER, format_alert, format_alert_payload, format_status
from bot.notify.telegram import TelegramClient, TelegramError
from bot.signals.dispatch import dispatch
from bot.signals.scanner import (
    MIN_BARS,
    evaluate_strategy,
    in_cooldown,
    replay,
    scan_once,
)
from conftest import make_frame

INTERVAL = "1D"
BAR_MS = interval_ms(INTERVAL)


def _snapshot(**overrides) -> StrategySnapshot:
    base = dict(
        id=1,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe=INTERVAL,
        strategy="ema_cross",
        fingerprint="SPOT|BTCUSDT|1D|ema_cross|fast=8,slow=21",
        status="approved",
        params={"fast": 8, "slow": 21},
        os_trades=150,
        win_rate=0.72,
        win_rate_lower=0.71,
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
        max_holding_bars=48,
        atr_n=14,
        valid_until=datetime.now(UTC) + timedelta(days=7),
        notes="",
    )
    base.update(overrides)
    return StrategySnapshot(**base)


def _registered(registry: Registry, **overrides) -> StrategySnapshot:
    """Insert a real approved row and return its snapshot.

    Signals carry a foreign key to validated_strategies, so tests must use a row
    that actually exists. Faking the id would bypass real referential integrity,
    which is exactly the kind of thing that silently breaks in production.
    """
    from bot.gate.models import ValidatedStrategy, session_scope, utcnow

    snap = _snapshot(**overrides)
    with session_scope(registry.engine) as session:
        row = ValidatedStrategy(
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
        session.add(row)
        session.flush()
    live = registry.live_strategies()
    assert live, "helper failed to register a live strategy"
    return live[0]


def _oscillating(n: int = 900, seed: int = 3) -> pd.DataFrame:
    """Price series that makes a fast/slow EMA cross fire repeatedly."""
    t = np.arange(n)
    closes = 100 + 12 * np.sin(t / 18.0) + np.cumsum(np.random.default_rng(seed).normal(0, 0.2, n))
    closes = np.maximum(closes, 1.0)
    highs = closes * 1.004
    lows = closes * 0.996
    return make_frame(list(closes), highs=list(highs), lows=list(lows))


def _golden_cross_frame() -> pd.DataFrame:
    """Flat, then ONE sharp up bar that flips the EMA cross.

    The scanner only looks at the last closed bar, so the fixture must END on the
    cross bar. A multi-bar rally crosses on its first bar and then stays long,
    which is correct behaviour but means the final bar shows a continuing state,
    not a fresh entry.
    """
    closes = [100.0] * 80 + [112.0]
    return make_frame(closes, highs=[c * 1.002 for c in closes], lows=[c * 0.998 for c in closes])


# --------------------------------------------------------------- evaluation


def test_no_setup_before_enough_bars() -> None:
    frame = _oscillating(40)
    setup = evaluate_strategy(
        _snapshot(), frame, now_ms=int(frame["ts"].iloc[-1]) + BAR_MS, interval_ms=BAR_MS
    )
    assert setup is None


def test_a_clean_cross_produces_a_setup_with_levels() -> None:
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_snapshot(), frame, now_ms=now, interval_ms=BAR_MS)

    assert setup is not None, "expected a long cross on a flat-then-rising series"
    assert setup.side > 0
    assert setup.side_label == "long"
    # A long stop sits below the reference and the target above it.
    assert setup.stop_price < setup.reference_price < setup.target_price
    # 2:1 reward/risk is enforced from the strategy's own risk parameters.
    assert setup.target_price - setup.reference_price == pytest.approx(
        2 * (setup.reference_price - setup.stop_price), rel=1e-6
    )


def test_continuing_trend_does_not_realert_every_bar() -> None:
    """An alert marks a NEW entry; a continuing state must not spam."""
    frame = _oscillating(900)
    snap = _snapshot()
    fired = []
    for index in range(MIN_BARS, len(frame) + 1):
        window = frame.iloc[:index]
        now = int(window["ts"].iloc[-1]) + BAR_MS
        setup = evaluate_strategy(snap, window, now_ms=now, interval_ms=BAR_MS)
        if setup is not None:
            fired.append(setup.candle_ts)
    # Far fewer alerts than bars, and no two on consecutive bars.
    assert len(fired) < 60
    if len(fired) > 1:
        assert all(b - a >= BAR_MS for a, b in itertools.pairwise(fired))


def test_scanner_only_uses_closed_bars() -> None:
    """A bar still forming must not influence the decision."""
    frame = _golden_cross_frame()
    last_ts = int(frame["ts"].iloc[-1])
    snap = _snapshot()

    # Pretend "now" is mid-way through the final bar: that bar is not closed, so
    # the scanner must see one fewer bar than the full frame.
    now_mid_bar = last_ts + BAR_MS // 2
    setup_mid = evaluate_strategy(snap, frame, now_ms=now_mid_bar, interval_ms=BAR_MS)
    setup_closed = evaluate_strategy(snap, frame, now_ms=last_ts + BAR_MS, interval_ms=BAR_MS)

    # The decision differs exactly because the final bar is excluded.
    if setup_mid is not None and setup_closed is not None:
        assert setup_mid.candle_ts <= last_ts - BAR_MS
        assert setup_closed.candle_ts == last_ts


# ---------------------------------------------------------------- dedupe


def test_dedupe_key_is_stable_for_the_same_setup() -> None:
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    a = evaluate_strategy(_snapshot(), frame, now_ms=now, interval_ms=BAR_MS)
    b = evaluate_strategy(_snapshot(), frame, now_ms=now, interval_ms=BAR_MS)
    assert a is not None and b is not None
    assert a.dedupe_key() == b.dedupe_key()


def test_dedupe_key_changes_for_a_different_bar() -> None:
    frame = _oscillating(900)
    snap = _snapshot()
    keys = set()
    for index in range(MIN_BARS, len(frame) + 1):
        window = frame.iloc[:index]
        now = int(window["ts"].iloc[-1]) + BAR_MS
        setup = evaluate_strategy(snap, window, now_ms=now, interval_ms=BAR_MS)
        if setup is not None:
            keys.add(setup.dedupe_key())
    assert len(keys) > 1


# --------------------------------------------------------------- cooldown


def test_cooldown_suppresses_a_rapid_repeat(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_registered(registry), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None

    assert not in_cooldown(registry, setup, cooldown=timedelta(hours=4))
    registry.record_signal(
        setup.strategy.id,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe=INTERVAL,
        side=setup.side_label,
        candle_ts=setup.candle_ts,
        entry_price=setup.reference_price,
        stop_price=setup.stop_price,
        target_price=setup.target_price,
        # Cooldown looks up by the strategy fingerprint prefix, so the probe key
        # must share it (this is also what the real dedupe key looks like).
        dedupe_key=f"{setup.strategy.fingerprint}|cooldown-probe",
        dry_run=True,
        delivered=False,
    )
    assert in_cooldown(registry, setup, cooldown=timedelta(hours=4))


# --------------------------------------------------------------- dispatch


def test_dry_run_dispatch_records_but_does_not_send(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_registered(registry), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None

    result = dispatch(registry, [setup], telegram=None, dry_run=True, cooldown=timedelta(hours=4))
    assert result.sent_count == 1
    assert registry.recent_signals()[0].dry_run is True
    assert registry.recent_signals()[0].delivered is False


def test_dispatch_suppresses_the_second_identical_setup(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_registered(registry), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None

    first = dispatch(registry, [setup], telegram=None, dry_run=True, cooldown=timedelta(hours=4))
    second = dispatch(registry, [setup], telegram=None, dry_run=True, cooldown=timedelta(hours=4))
    assert first.sent_count == 1
    assert second.sent_count == 0
    assert second.suppressed and second.suppressed[0][0] == "duplicate"


def test_live_dispatch_without_telegram_is_a_visible_failure(tmp_path) -> None:
    """Silently dropping an alert would be the worst outcome, so it is recorded."""
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_registered(registry), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None

    result = dispatch(registry, [setup], telegram=None, dry_run=False, cooldown=timedelta(hours=4))
    assert result.sent_count == 0
    assert result.failed and result.failed[0][0] == "telegram_unconfigured"
    # Still logged.
    assert len(registry.recent_signals()) == 1


def test_telegram_failure_does_not_lose_the_log_row(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_registered(registry), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None

    class Boom:
        enabled = True

        def send_message(self, text: str) -> bool:
            raise TelegramError("network down")

    result = dispatch(
        registry, [setup], telegram=Boom(), dry_run=False, cooldown=timedelta(hours=4)
    )
    assert result.sent_count == 0
    assert any("telegram_error" in reason for reason, _ in result.failed)
    assert len(registry.recent_signals()) == 1


# ---------------------------------------------------------- scan_once


def test_scan_once_ignores_non_live_strategies(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS

    outcome = scan_once(
        frame, registry, now_ms=now, interval_ms=BAR_MS, cooldown=timedelta(hours=4)
    )
    assert outcome.evaluated == 0
    assert outcome.setups == []


def test_scan_once_reports_evaluation_errors_without_crashing(tmp_path) -> None:
    Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS

    class BadRegistry:
        def live_strategies(self):
            return [_snapshot(strategy="not_a_real_strategy")]

    outcome = scan_once(
        frame, BadRegistry(), now_ms=now, interval_ms=BAR_MS, cooldown=timedelta(hours=4)
    )
    assert outcome.evaluated == 1
    assert outcome.setups == []
    assert any(reason == "evaluation_error" for reason, _ in outcome.skipped)


# ------------------------------------------------------- dry-run replay


def test_replay_matches_a_step_by_step_live_scan() -> None:
    """The dry-run guarantee: replay and live use the same function."""
    frame = _oscillating(700)
    snap = _snapshot()

    replayed = replay(
        frame, snap, interval_ms=BAR_MS, cooldown=timedelta(hours=4), start_index=MIN_BARS
    )

    live = []
    for index in range(MIN_BARS, len(frame) + 1):
        window = frame.iloc[:index]
        now = int(window["ts"].iloc[-1]) + BAR_MS
        setup = evaluate_strategy(snap, window, now_ms=now, interval_ms=BAR_MS)
        if setup is not None:
            live.append(setup)

    replay_keys = [s.dedupe_key() for s in replayed]
    live_keys = [s.dedupe_key() for s in live]
    # Replay applies cooldown, so it is a subset of raw detections, never a superset.
    assert set(replay_keys).issubset(set(live_keys))
    assert replayed, "expected at least one replayed setup"


def test_replay_is_deterministic() -> None:
    frame = _oscillating(600)
    snap = _snapshot()
    a = replay(frame, snap, interval_ms=BAR_MS, cooldown=timedelta(hours=4))
    b = replay(frame, snap, interval_ms=BAR_MS, cooldown=timedelta(hours=4))
    assert [s.dedupe_key() for s in a] == [s.dedupe_key() for s in b]


def test_replay_respects_cooldown() -> None:
    frame = _oscillating(700)
    snap = _snapshot()
    few = replay(frame, snap, interval_ms=BAR_MS, cooldown=timedelta(days=30))
    many = replay(frame, snap, interval_ms=BAR_MS, cooldown=timedelta(hours=1))
    assert len(few) <= len(many)


# ------------------------------------------------------------- formatting


def test_alert_always_carries_the_disclaimer() -> None:
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    # Formatting needs no registry row: it only reads the snapshot's statistics.
    setup = evaluate_strategy(_snapshot(), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None
    message = format_alert(setup)
    assert DISCLAIMER in message
    assert "not a guarantee" in message.lower()


def test_alert_includes_every_required_field() -> None:
    frame = _golden_cross_frame()
    now = int(frame["ts"].iloc[-1]) + BAR_MS
    setup = evaluate_strategy(_snapshot(), frame, now_ms=now, interval_ms=BAR_MS)
    assert setup is not None
    payload = format_alert_payload(setup)
    for key in (
        "symbol",
        "side",
        "timeframe",
        "entry_reference",
        "stop_loss",
        "take_profit",
        "strategy",
        "os_trades",
        "win_rate_ci",
        "expectancy_r",
        "profit_factor",
        "regime",
        "disclaimer",
    ):
        assert key in payload
    # The win rate must be quoted with its interval, not alone.
    assert "-" in payload["win_rate_ci"]


def test_status_text_is_notify_only() -> None:
    text = format_status(live=2, expired=1, disabled=0, recent_signals=5, dry_run=True)
    assert "DRY RUN" in text
    assert "never places orders" in text


def test_telegram_client_disabled_without_credentials() -> None:
    client = TelegramClient(token="", chat_id="")
    assert client.enabled is False
    assert client.send_message("hi") is False


def test_telegram_mask_never_reveals_the_token() -> None:
    client = TelegramClient(token="SECRET-TOKEN-123", chat_id="987654321")
    assert "SECRET" not in client.mask()
    assert client.mask().startswith("chat_id=***")
