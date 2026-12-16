"""15 Min Trade: BX Trender approximation, entry/exit rules, risk controls, UI.

The indicator approximation is tested for causality and its published
definitions. The strategy decision rules are tested with controlled indicator
series so every required condition can be isolated, and the engine tests verify
that signal exits, emergency stops, timeout and the daily-loss breaker keep the
existing next-bar-open, stop-first execution model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import bot.strategies.fifteen_min as fifteen_min
from bot.analytics.report import run_report
from bot.analytics.trade_chart import build_chart_payload, trade_record
from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.features.bxtrender import (
    IMPLEMENTATION_LABEL,
    PROVENANCE_NOTE,
    BXTrenderConfig,
    BXTrenderResult,
    bx_trender,
)
from bot.strategies import STRATEGIES, get_strategy, resolve_strategy_name
from bot.strategies.base import FLAT, LONG, SHORT, RiskParams, Signals
from bot.strategies.fifteen_min import (
    EMA_FAST,
    EMA_MID,
    EMA_SLOW,
    FifteenMinIndicators,
    FifteenMinTrade,
)
from bot.web import template, tester
from bot.web.state import build_state
from conftest import BASE_TS, DAY_MS, make_frame

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _close_series(n: int = 500, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    values = 100.0 + 5.0 * np.sin(t / 15.0) + np.cumsum(rng.normal(0.0, 0.6, n))
    return pd.Series(np.maximum(values, 1.0), dtype="float64")


def _flag_series(n: int, indices: list[int] | range, *, default: bool = False) -> pd.Series:
    arr = [default] * n
    for i in indices:
        arr[i] = not default
    return pd.Series(arr, index=pd.RangeIndex(n), dtype=bool)


def _value_series(n: int, value: float) -> pd.Series:
    return pd.Series([float(value)] * n, index=pd.RangeIndex(n), dtype="float64")


def _fake_indicators(
    n: int,
    *,
    bull_align: list[int] | range = (),
    bear_align: list[int] | range = (),
    touch_long: list[int] | range = (),
    touch_short: list[int] | range = (),
    bull_signal: list[int] | range = (),
    bear_signal: list[int] | range = (),
    trend_green: list[int] | range = (),
    trend_red: list[int] | range = (),
    fast: float = 101.0,
    mid: float = 95.0,
    slow: float = 90.0,
) -> FifteenMinIndicators:
    zeros = _value_series(n, 0.0)
    bx = BXTrenderResult(
        short_term=zeros,
        trend=zeros,
        signal=zeros,
        bull_signal=_flag_series(n, list(bull_signal)),
        bear_signal=_flag_series(n, list(bear_signal)),
        trend_green=_flag_series(n, list(trend_green)),
        trend_red=_flag_series(n, list(trend_red)),
    )
    return FifteenMinIndicators(
        ema_fast=_value_series(n, fast),
        ema_mid=_value_series(n, mid),
        ema_slow=_value_series(n, slow),
        bx=bx,
        bull_align=_flag_series(n, list(bull_align)),
        bear_align=_flag_series(n, list(bear_align)),
        touch_long=_flag_series(n, list(touch_long)),
        touch_short=_flag_series(n, list(touch_short)),
    )


def _flat_frame(n: int = 40, *, interval_ms: int = DAY_MS) -> pd.DataFrame:
    return make_frame(
        [100.0] * n,
        opens=[100.0] * n,
        highs=[101.0] * n,
        lows=[99.0] * n,
        interval_ms=interval_ms,
    )


def _use(monkeypatch: pytest.MonkeyPatch, ind: FifteenMinIndicators) -> None:
    monkeypatch.setattr(fifteen_min, "compute_indicators", lambda df: ind)


# ------------------------------------------------- BX Trender approximation


def test_bx_approximation_is_labelled_and_causal() -> None:
    close = _close_series(400)
    full = bx_trender(close)
    prefix = bx_trender(close.iloc[:250])
    assert full.label == IMPLEMENTATION_LABEL == "BX Trender Approximation"
    assert "could not be verified" in PROVENANCE_NOTE
    assert "does not claim to reproduce" in PROVENANCE_NOTE
    for name in ("short_term", "trend", "signal"):
        pd.testing.assert_series_equal(
            full.__getattribute__(name).iloc[:250].reset_index(drop=True),
            prefix.__getattribute__(name).reset_index(drop=True),
            check_names=False,
        )
    for name in (
        "bull_signal",
        "bear_signal",
        "trend_green",
        "trend_red",
    ):
        pd.testing.assert_series_equal(
            full.__getattribute__(name).iloc[:250].reset_index(drop=True),
            prefix.__getattribute__(name).reset_index(drop=True),
            check_names=False,
        )


def test_bx_signal_and_trend_definitions_hold_on_real_data() -> None:
    result = bx_trender(_close_series(500))
    prev1 = result.signal.shift(1)
    prev2 = result.signal.shift(2)
    assert (result.bull_signal == ((result.signal > prev1) & (prev1 < prev2)).fillna(False)).all()
    assert (result.bear_signal == ((result.signal < prev1) & (prev1 > prev2)).fillna(False)).all()
    assert not bool((result.bull_signal & result.bear_signal).any())
    assert bool(result.bull_signal.any()) and bool(result.bear_signal.any())
    trend_prev = result.trend.shift(1)
    green = ((result.trend > 0) & (result.trend > trend_prev)).fillna(False)
    red = ((result.trend < 0) & (result.trend < trend_prev)).fillna(False)
    assert (result.trend_green == green).all()
    assert (result.trend_red == red).all()
    assert not bool((result.trend_green & result.trend_red).any())
    assert bool(result.trend_green.any()) and bool(result.trend_red.any())


def test_bx_config_is_configurable() -> None:
    close = _close_series(200)
    a = bx_trender(close, config=BXTrenderConfig(t3_length=3, t3_b=0.5))
    b = bx_trender(close, config=BXTrenderConfig())
    assert not a.signal.equals(b.signal)


def test_ema_cloud_alignment_and_touch_are_causal() -> None:
    n = 320
    closes = [100.0 + 0.25 * i for i in range(n)]
    frame = make_frame(closes, highs=[c + 0.1 for c in closes], lows=[c - 0.1 for c in closes])
    ind = fifteen_min.compute_indicators(frame)
    assert EMA_FAST == 21 and EMA_MID == 89 and EMA_SLOW == 200
    assert bool(ind.bull_align.iloc[-1]) is True
    assert bool(ind.bear_align.iloc[-1]) is False
    assert bool(ind.touch_long.iloc[-1]) == bool(frame["low"].iloc[-1] <= ind.ema_mid.iloc[-1])
    assert bool(ind.touch_short.iloc[-1]) == bool(frame["high"].iloc[-1] >= ind.ema_mid.iloc[-1])
    prefix = fifteen_min.compute_indicators(frame.iloc[:150])
    pd.testing.assert_series_equal(
        ind.ema_mid.iloc[:150].reset_index(drop=True),
        prefix.ema_mid.reset_index(drop=True),
        check_names=False,
    )


# ------------------------------------------------------- entry conditions


def test_long_entry_requires_all_five_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 30
    frame = _flat_frame(n)
    ind = _fake_indicators(
        n,
        bull_align=range(10, 14),
        touch_long=[10],
        bull_signal=[13],
        trend_green=[13],
        fast=101.0,
        mid=95.0,
        slow=90.0,
    )
    _use(monkeypatch, ind)
    signals = FifteenMinTrade(pullback_window=4, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(take_profit_atr=0.0)
    )
    assert int(signals.position.iloc[12]) == FLAT
    assert int(signals.position.iloc[13]) == LONG
    assert int(signals.position.iloc[14]) == LONG
    assert np.isfinite(signals.stop_atr.iloc[13])
    assert signals.stop_atr.iloc[13] > 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"bull_align": range(10, 13), "bear_align": [13]},  # wrong alignment
        {"bull_signal": []},  # missing BX bullish signal
        {"trend_green": []},  # trend not green / above zero
        {"slow": 110.0},  # confirmation close not above EMA 200
        {"touch_long": []},  # no EMA 89 pullback
        {"bull_align": range(10, 15), "touch_long": [10], "bull_signal": [14],
         "trend_green": [14], "entry_at": 14},  # pullback expired (window=4)
    ],
)
def test_long_entry_rejected_when_any_condition_missing(
    monkeypatch: pytest.MonkeyPatch, overrides: dict
) -> None:
    n = 30
    frame = _flat_frame(n)
    entry_at = overrides.pop("entry_at", 13)
    if "bull_signal" not in overrides:
        overrides["bull_signal"] = [entry_at]
    if "trend_green" not in overrides:
        overrides["trend_green"] = [entry_at]
    if "bull_align" not in overrides:
        overrides["bull_align"] = range(10, entry_at + 1)
    if "touch_long" not in overrides:
        overrides["touch_long"] = [10]
    _use(monkeypatch, _fake_indicators(n, **overrides))
    signals = FifteenMinTrade(pullback_window=4, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(take_profit_atr=0.0)
    )
    assert not bool((signals.position == LONG).any())


def test_short_entry_requires_all_five_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 30
    frame = _flat_frame(n)
    ind = _fake_indicators(
        n,
        bear_align=range(10, 14),
        touch_short=[10],
        bear_signal=[13],
        trend_red=[13],
        fast=101.0,
        mid=105.0,
        slow=110.0,
    )
    _use(monkeypatch, ind)
    signals = FifteenMinTrade(pullback_window=4, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(take_profit_atr=0.0)
    )
    assert int(signals.position.iloc[12]) == FLAT
    assert int(signals.position.iloc[13]) == SHORT
    assert int(signals.position.iloc[14]) == SHORT


@pytest.mark.parametrize(
    "overrides",
    [
        {"bear_align": range(10, 13), "bull_align": [13]},
        {"bear_signal": []},
        {"trend_red": []},
        {"fast": 90.0},  # confirmation close not below EMA 21 (100 < 90 false)
        {"touch_short": []},
        {"bear_align": range(10, 15), "touch_short": [10], "bear_signal": [14],
         "trend_red": [14], "entry_at": 14},
    ],
)
def test_short_entry_rejected_when_any_condition_missing(
    monkeypatch: pytest.MonkeyPatch, overrides: dict
) -> None:
    n = 30
    frame = _flat_frame(n)
    entry_at = overrides.pop("entry_at", 13)
    if "bear_signal" not in overrides:
        overrides["bear_signal"] = [entry_at]
    if "trend_red" not in overrides:
        overrides["trend_red"] = [entry_at]
    if "bear_align" not in overrides:
        overrides["bear_align"] = range(10, entry_at + 1)
    if "touch_short" not in overrides:
        overrides["touch_short"] = [10]
    _use(monkeypatch, _fake_indicators(n, **overrides))
    signals = FifteenMinTrade(pullback_window=4, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(take_profit_atr=0.0)
    )
    assert not bool((signals.position == SHORT).any())


def test_opposing_signals_flatten_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 40
    frame = _flat_frame(n)
    ind = _fake_indicators(
        n,
        bull_align=range(10, 16),
        touch_long=[10],
        bull_signal=[13],
        trend_green=[13],
        bear_signal=[20, 25],
        bear_align=range(22, 30),
        touch_short=[22],
        trend_red=[25],
        fast=101.0,
        mid=95.0,
        slow=90.0,
    )
    _use(monkeypatch, ind)
    signals = FifteenMinTrade(pullback_window=4, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(take_profit_atr=0.0)
    )
    pos = signals.position
    assert int(pos.iloc[13]) == LONG
    assert int(pos.iloc[19]) == LONG
    assert int(pos.iloc[20]) == FLAT  # long exits on bearish signal
    assert int(pos.iloc[25]) == SHORT  # armed short enters on bearish signal
    # A short stays short until a bullish opposing signal, not a bearish one.
    ind2 = _fake_indicators(
        n,
        bear_align=range(10, 20),
        touch_short=[10],
        bear_signal=[13],
        trend_red=[13],
        bull_signal=[18],
        fast=101.0,
        mid=105.0,
        slow=110.0,
    )
    _use(monkeypatch, ind2)
    signals2 = FifteenMinTrade(pullback_window=4, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(take_profit_atr=0.0)
    )
    assert int(signals2.position.iloc[13]) == SHORT
    assert int(signals2.position.iloc[17]) == SHORT
    assert int(signals2.position.iloc[18]) == FLAT


# --------------------------------------------------------- engine behaviour


def test_no_fixed_target_signal_exit_uses_next_bar_open(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 60
    lows = [99.0] * 21 + [99.5] * (n - 21)
    frame = make_frame(
        [100.0] * n, opens=[100.0] * n, highs=[101.0] * n, lows=lows
    )
    ind = _fake_indicators(
        n,
        bull_align=range(15, 22),
        touch_long=[15],
        bull_signal=[20],
        trend_green=[20],
        bear_signal=[25],
        fast=101.0,
        mid=95.0,
        slow=90.0,
    )
    _use(monkeypatch, ind)
    signals = FifteenMinTrade(pullback_window=6, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(atr_n=2, take_profit_atr=0.0)
    )
    result = run_backtest(
        frame,
        signals,
        risk=RiskParams(atr_n=2, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=100),
        costs=ZERO_COST,
        interval_ms=DAY_MS,
    )
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert int(trade["entry_ts"]) == int(frame["ts"].iloc[21])  # next-bar-open fill
    assert int(trade["exit_ts"]) == int(frame["ts"].iloc[26])  # opposing signal fill
    assert trade["exit_reason"] == "signal"
    assert np.isnan(float(trade["target_price"]))
    assert trade["target_path"] == "[]"
    assert float(trade["r_multiple"]) == pytest.approx(float(trade["gross_r"]))


def test_emergency_stop_override_and_stop_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 60
    closes = [100.0] * n
    highs = [101.0] * n
    lows = [99.0] * 21 + [99.5] * (n - 21)
    opens = [100.0] * n
    # Drop through the swing-based stop two bars after entry.
    lows[24] = 89.0
    closes[24] = 95.0
    frame = make_frame(closes, opens=opens, highs=highs, lows=lows)
    ind = _fake_indicators(
        n,
        bull_align=range(15, 22),
        touch_long=[15],
        bull_signal=[20],
        trend_green=[20],
        bear_signal=[24],
        fast=101.0,
        mid=95.0,
        slow=90.0,
    )
    _use(monkeypatch, ind)
    signals = FifteenMinTrade(pullback_window=6, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(atr_n=2, stop_atr=2.0, take_profit_atr=0.0)
    )
    # Swing low over bars 15..19 is 99; close 100 -> distance 1; ATR 2 -> 0.5 ATR.
    assert float(signals.stop_atr.iloc[20]) == pytest.approx(0.5)
    result = run_backtest(
        frame,
        signals,
        risk=RiskParams(atr_n=2, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=100),
        costs=ZERO_COST,
        interval_ms=DAY_MS,
    )
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert float(trade["exit_price"]) == pytest.approx(99.0)
    assert np.isnan(float(trade["target_price"]))


def test_max_holding_period_exits_as_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 60
    lows = [99.0] * 21 + [99.5] * (n - 21)
    frame = make_frame(
        [100.0] * n, opens=[100.0] * n, highs=[101.0] * n, lows=lows
    )
    ind = _fake_indicators(
        n,
        bull_align=range(15, 22),
        touch_long=[15],
        bull_signal=[20],
        trend_green=[20],
        bear_signal=[24],
        fast=101.0,
        mid=95.0,
        slow=90.0,
    )
    _use(monkeypatch, ind)
    signals = FifteenMinTrade(pullback_window=6, swing_lookback=5).generate_signals(
        frame, risk=RiskParams(atr_n=2, take_profit_atr=0.0)
    )
    result = run_backtest(
        frame,
        signals,
        risk=RiskParams(atr_n=2, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=3),
        costs=ZERO_COST,
        interval_ms=DAY_MS,
    )
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "timeout"
    assert int(trade["bars_held"]) == 3
    assert np.isnan(float(trade["target_price"]))


def test_daily_loss_breaker_blocks_same_day_entries() -> None:
    n = 40
    interval_ms = 15 * 60_000
    closes = [100.0] * n
    highs = [101.0] * n
    lows = [99.0] * n
    opens = [100.0] * n
    # Stop is 98 (1 ATR below entry); bar 12 trades through it.
    lows[12] = 97.0
    closes[12] = 99.0
    frame = make_frame(
        closes, opens=opens, highs=highs, lows=lows,
        interval_ms=interval_ms, start_ms=BASE_TS,
    )
    mapping = dict.fromkeys(range(10, 35), LONG)
    signals = Signals(pd.Series([mapping.get(i, FLAT) for i in range(n)], dtype="int8"))
    risk = RiskParams(
        atr_n=2,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=20,
        max_daily_loss_r=1.0,
    )
    blocked = run_backtest(frame, signals, risk=risk, costs=ZERO_COST, interval_ms=interval_ms)
    assert len(blocked.trades) == 1
    assert blocked.trades.iloc[0]["exit_reason"] == "stop"
    assert float(blocked.trades.iloc[0]["r_multiple"]) <= -1.0

    unblocked = run_backtest(
        frame,
        signals,
        risk=RiskParams(
            atr_n=2, stop_atr=1.0, take_profit_atr=0.0, max_holding_bars=20,
            max_daily_loss_r=0.0,
        ),
        costs=ZERO_COST,
        interval_ms=interval_ms,
    )
    assert len(unblocked.trades) >= 2


# ------------------------------------------------ reports, aliases, dashboard


def test_strategy_registration_alias_and_defaults() -> None:
    assert "15_min_trade" in STRATEGIES
    assert resolve_strategy_name("15 Min Trade") == "15_min_trade"
    assert get_strategy("15 Min Trade") is FifteenMinTrade
    risk = FifteenMinTrade.default_risk()
    assert risk.take_profit_atr == 0.0
    assert risk.max_daily_loss_r > 0
    assert FifteenMinTrade.default_risk_pct == 0.02
    entry = FifteenMinTrade.catalog_entry()
    assert entry["display_name"] == "15 Min Trade"
    assert entry["indicator_label"] == IMPLEMENTATION_LABEL
    assert entry["default_risk"]["take_profit_atr"] == 0.0
    method = FifteenMinTrade.methodology()
    assert method["indicator"] == IMPLEMENTATION_LABEL
    assert "could not be verified" in method["provenance"]


def test_report_marks_no_fixed_target_and_indicator_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 500
    close = _close_series(n)
    frame = make_frame(
        list(close),
        highs=list(close * 1.002),
        lows=list(close * 0.998),
        interval_ms=15 * 60_000,
    )

    def _fake_for_trimmed(df: pd.DataFrame) -> FifteenMinIndicators:
        m = len(df)
        px = float(df["close"].iloc[105])
        return _fake_indicators(
            m,
            bull_align=range(100, 106),
            touch_long=[100],
            bull_signal=[105],
            trend_green=[105],
            bear_signal=[115],
            fast=px + 10.0,
            mid=px + 5.0,
            slow=px - 10.0,
        )

    monkeypatch.setattr(fifteen_min, "compute_indicators", _fake_for_trimmed)
    report = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="15m",
        strategy="15 Min Trade",
        equity=1000.0,
        risk_pct=0.02,
    )
    assert report.strategy == "15_min_trade"
    assert report.indicator_label == IMPLEMENTATION_LABEL
    assert report.trades >= 1
    assert np.isinf(report.tp_sl_ratio)
    data = report.as_dict()
    assert data["tp_sl_ratio"] is None
    assert data["indicator_label"] == IMPLEMENTATION_LABEL


def test_tester_accepts_display_name_and_strategy_defaults() -> None:
    req = tester.parse_request(
        {
            "strategy": "15 Min Trade",
            "market": "SPOT",
            "symbol": "BTCUSDT",
            "timeframe": "15m",
        }
    )
    assert req["strategy"] == "15_min_trade"
    assert req["risk_pct"] == pytest.approx(0.02)
    assert req["take_profit_atr"] == 0.0
    assert req["max_holding_bars"] == 192
    assert req["max_daily_loss_r"] == 3.0
    with pytest.raises(tester.RequestError, match="take_profit_atr"):
        tester.parse_request({"strategy": "15_min_trade", "take_profit_atr": -1})


def test_chart_payload_has_causal_overlays_and_no_target_record() -> None:
    n = 420
    close = _close_series(n)
    frame = make_frame(
        list(close),
        highs=list(close * 1.003),
        lows=list(close * 0.997),
        interval_ms=15 * 60_000,
    )
    entry_i, exit_i = 320, 326
    row = {
        "entry_ts": float(frame["ts"].iloc[entry_i]),
        "exit_ts": float(frame["ts"].iloc[exit_i]),
        "side": 1.0,
        "entry_price": float(frame["close"].iloc[entry_i]),
        "exit_price": float(frame["close"].iloc[exit_i]),
        "stop_price": float(frame["close"].iloc[entry_i]) * 0.99,
        "target_price": float("nan"),
        "risk_per_unit": 1.0,
        "bars_held": 6.0,
        "exit_reason": "signal",
        "gross_r": -0.5,
        "r_multiple": -0.5,
        "return_pct": -0.5,
        "fees_paid": 0.0,
        "funding_paid": 0.0,
        "stop_path": (
            f"[[{int(frame['ts'].iloc[entry_i])}, "
            f"{float(frame['close'].iloc[entry_i]) * 0.99:.4f}, \"initial\"]]"
        ),
        "target_path": "[]",
        "params": {"pullback_window": 8, "swing_lookback": 10},
    }
    record = trade_record(
        row,
        0,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="15m",
        strategy="15_min_trade",
        params=row["params"],
        equity_before=1000.0,
        risk_pct=0.02,
    )
    assert record["has_fixed_target"] is False
    assert record["initial_target"] is None
    payload = build_chart_payload(record, row, frame, context_bars=20)
    ov = payload["overlays"]
    assert ov["kind"] == "15_min_trade"
    assert ov["indicator_label"] == IMPLEMENTATION_LABEL
    assert "does not claim to reproduce" in ov["provenance"]
    candles = payload["candles"]
    for key in ("ema_fast", "ema_mid", "ema_slow"):
        assert len(ov[key]) == len(candles)
    for key in ("short", "trend", "signal", "bull_signal", "bear_signal",
                "trend_green", "trend_red"):
        assert len(ov["bx"][key]) == len(candles)
    assert ov["confirmation_index"] == payload["signal_index"]
    assert ov["pullback_side"] == "long"
    assert set(ov["entry_conditions"]) == {
        "bull_align",
        "bear_align",
        "bx_bull_signal",
        "bx_bear_signal",
        "trend_green",
        "trend_red",
        "close_above_ema200",
        "close_below_ema21",
    }
    assert ov["pullback_index"] is None or 0 <= ov["pullback_index"] < len(candles)


def test_dashboard_catalog_shows_strategy_and_approximation(tmp_path) -> None:
    state = build_state(
        registry_url=f"sqlite:///{tmp_path / 'reg.sqlite'}",
        data_root=tmp_path / "ohlcv",
        reports_dir=tmp_path / "reports",
    )
    entries = {e["name"]: e for e in state["strategy_catalog"]}
    assert "15_min_trade" in entries
    entry = entries["15_min_trade"]
    assert entry["display_name"] == "15 Min Trade"
    assert entry["indicator_label"] == "BX Trender Approximation"
    assert entry["gate_status"] == "not_validated"
    assert entry["methodology"]["provenance"] == PROVENANCE_NOTE
    assert entry["default_risk"]["take_profit_atr"] == 0.0
    page = template.render(state)
    assert "Strategy catalog" in page
    assert "15 Min Trade" in page
    assert "BX Trender Approximation" in page
    assert "data-catalog-toggle" in page
    assert "strategy_catalog" in page
    assert "bxPanel" in page
    assert "EMA 89 pullback" in page
    assert "confirmation candle" in page
    assert "No fixed TP" in page
    assert "Emergency SL" in page
    assert "Not a verified TradingView reproduction" in page
    assert "max_daily_loss_r" in page
