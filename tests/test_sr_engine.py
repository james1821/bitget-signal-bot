"""Tests for the S/R level engine, S/R strategy and new execution primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.features.sr_levels import (
    SRConfig,
    build_context_features,
    build_sr_features,
    find_pivots,
    resample_utc,
)
from bot.strategies.base import LONG, SHORT, RiskParams, Signals, Strategy
from bot.strategies.sr_perp import SRPerpStrategy
from bot.validation.sr_research import build_feature_frame
from conftest import DAY_MS, BASE_TS, atr_bars, flat_signals

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _run(frame, signals, *, risk, costs=ZERO_COST, perp=False, interval_ms=DAY_MS):
    return run_backtest(
        frame, signals, risk=risk, costs=costs, interval_ms=interval_ms, perp=perp
    )


def _pulse_signals(n: int, triggers: dict[int, int], **kwargs) -> Signals:
    pos = [0] * n
    for idx, side in triggers.items():
        pos[idx] = side
    return Signals(pd.Series(pos, dtype="int8"), **kwargs)


# ------------------------------------------------------- pivot confirmation


def test_pivot_only_confirmed_after_right_bars() -> None:
    n = 40
    prices = [100.0] * n
    prices[20] = 110.0
    highs = [p + 0.5 for p in prices]
    highs[20] = 110.0
    lows = [p - 0.5 for p in prices]
    frame = pd.DataFrame(
        {
            "ts": [BASE_TS + i * 900_000 for i in range(n)],
            "open": prices,
            "high": highs,
            "low": lows,
            "close": prices,
            "volume": [1.0] * n,
        }
    )
    pivots = find_pivots(frame, timeframe="15m", interval_ms=900_000, left=2, right=3)
    highs_p = [p for p in pivots if p.kind == "high" and p.price == 110.0]
    assert len(highs_p) == 1
    # Pivot bar is index 20, confirmation is the close of bar 20 + 3 = 23.
    assert highs_p[0].confirm_ts == BASE_TS + 23 * 900_000 + 900_000


def test_sr_features_are_causal_prefix_and_future_shuffle() -> None:
    rng = np.random.default_rng(7)
    n = 900
    ret = rng.normal(0.0, 0.002, size=n)
    close = 100.0 * np.exp(np.cumsum(ret))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.001, size=n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.001, size=n)))
    open_ = np.r_[close[0], close[:-1]]
    frame = pd.DataFrame(
        {
            "ts": [BASE_TS + i * 900_000 for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100, 1000, size=n),
        }
    )
    cfg = SRConfig(left=3, right=3, use_htf=True, use_prev_levels=True, use_round=True)
    full = build_sr_features(frame, cfg=cfg)
    prefix = build_sr_features(frame.iloc[:750].reset_index(drop=True), cfg=cfg)
    cols = [c for c in full.columns if c.startswith(("sup", "res")) and not c.endswith("_id")]
    # The first 700 bars must be identical: later bars cannot change them.
    for col in cols:
        a = full[col].iloc[:700]
        b = prefix[col].iloc[:700]
        if pd.api.types.is_numeric_dtype(a):
            assert np.allclose(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64"), equal_nan=True), col
        else:
            assert a.astype(str).tolist() == b.astype(str).tolist(), col
    # Shuffle the future: bars before the cut must still be identical.
    shuffled = frame.copy()
    cut = 750
    future = shuffled.iloc[cut:].copy()
    future["high"] = future["high"].to_numpy()[::-1]
    future["low"] = future["low"].to_numpy()[::-1]
    future["close"] = future["close"].to_numpy()[::-1]
    shuffled.iloc[cut:] = future
    after = build_sr_features(shuffled, cfg=cfg)
    for col in cols:
        a = full[col].iloc[:cut]
        b = after[col].iloc[:cut]
        if pd.api.types.is_numeric_dtype(a):
            assert np.allclose(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64"), equal_nan=True), col
        else:
            assert a.astype(str).tolist() == b.astype(str).tolist(), col


def test_context_features_are_causal() -> None:
    rng = np.random.default_rng(11)
    n = 600
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=n)))
    frame = pd.DataFrame(
        {
            "ts": [BASE_TS + i * 900_000 for i in range(n)],
            "open": np.r_[close[0], close[:-1]],
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.ones(n),
        }
    )
    full = build_context_features(frame)
    prefix = build_context_features(frame.iloc[:450].reset_index(drop=True))
    for col in ("atr_pct", "adx14", "regime", "vol_regime", "htf_1H_bias"):
        a = full[col].iloc[:400]
        b = prefix[col].iloc[:400]
        if pd.api.types.is_numeric_dtype(a):
            assert np.allclose(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64"), equal_nan=True), col
        else:
            assert a.astype(str).tolist() == b.astype(str).tolist(), col


# ------------------------------------------------------- execution realism


def test_limit_requires_trade_through_not_just_touch() -> None:
    frame = atr_bars([100.0] * 7, lows=[99.5, 99.0, 99.5, 99.5, 99.5, 99.5, 99.5])
    base = dict(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        signal_exit_enabled=False,
        limit_entry=True,
        limit_cancel_on_signal_gone=False,
    )
    limit = pd.Series([99.0] + [np.nan] * 6)
    sig = _pulse_signals(7, {0: LONG}, limit_price=limit)
    risk = RiskParams(limit_require_through=True, **base)
    touch_only = _run(frame, sig, risk=risk)
    assert touch_only.trades.empty, "a mere touch must not fill a through-only limit"

    frame2 = atr_bars([100.0] * 7, lows=[99.5, 98.99, 99.5, 99.5, 99.5, 99.5, 99.5])
    filled = _run(frame2, sig, risk=risk)
    assert len(filled.trades) == 1
    assert filled.trades.iloc[0]["entry_price"] == pytest.approx(99.0)
    assert filled.limit_orders_filled == 1


def test_absolute_stop_target_and_floor() -> None:
    frame = atr_bars([100.0, 100.0, 101.0, 104.0, 104.0, 104.0], range_width=1.0)
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        signal_exit_enabled=False,
        stop_floor_atr=0.0,
    )
    stop = pd.Series([98.5] + [np.nan] * 5)
    target = pd.Series([103.0] + [np.nan] * 5)
    sig = _pulse_signals(6, {0: LONG}, stop_price=stop, target_price=target)
    result = _run(frame, sig, risk=risk)
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["stop_price"] == pytest.approx(98.5)
    assert trade["target_price"] == pytest.approx(103.0)
    assert trade["exit_reason"] == "target"

    # stop_floor_atr widens an absolute stop that is too close to entry.
    risk_floor = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        signal_exit_enabled=False,
        stop_floor_atr=3.0,
    )
    result2 = _run(frame, sig, risk=risk_floor)
    assert len(result2.trades) == 1
    assert result2.trades.iloc[0]["stop_price"] == pytest.approx(97.0)


def test_limit_pending_persists_with_pulse_signals() -> None:
    # Signal on bar 0, limit not touched until bar 3; with pulse signals the
    # order must survive while limit_cancel_on_signal_gone=False.
    lows = [99.5, 99.5, 99.5, 98.5, 99.5, 99.5, 99.5, 99.5]
    frame = atr_bars([100.0] * 8, lows=lows)
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        signal_exit_enabled=False,
        limit_entry=True,
        limit_timeout_bars=4,
        limit_require_through=True,
        limit_cancel_on_signal_gone=False,
    )
    limit = pd.Series([99.0] + [np.nan] * 7)
    sig = _pulse_signals(8, {0: LONG}, limit_price=limit)
    result = _run(frame, sig, risk=risk)
    assert result.limit_orders_placed == 1
    assert result.limit_orders_filled == 1
    assert result.trades.iloc[0]["entry_ts"] == frame["ts"].iloc[3]


def test_funding_charges_long_and_credits_short_in_r() -> None:
    frame = atr_bars([100.0] * 6, funding_rate=0.001)
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=4,
        signal_exit_enabled=False,
    )
    long_res = _run(frame, _pulse_signals(6, {0: LONG}), risk=risk, perp=True)
    short_res = _run(frame, _pulse_signals(6, {0: SHORT}), risk=risk, perp=True)
    assert long_res.trades.iloc[0]["funding_r"] > 0
    assert short_res.trades.iloc[0]["funding_r"] < 0
    assert long_res.trades.iloc[0]["r_multiple"] == pytest.approx(
        long_res.trades.iloc[0]["gross_r"]
        - long_res.trades.iloc[0]["fees_r"]
        - long_res.trades.iloc[0]["funding_r"]
    )


def test_liquidation_flag_marks_tiny_stop_with_high_required_leverage() -> None:
    frame = atr_bars([100.0] * 5, range_width=0.05)
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=10,
        signal_exit_enabled=False,
        leverage=10.0,
        risk_per_trade=0.01,
    )
    result = _run(frame, _pulse_signals(5, {0: LONG}), risk=risk)
    assert len(result.trades) == 1
    # Stop distance 0.05 = 0.05% -> 1% risk needs 20x leverage.
    assert bool(result.trades.iloc[0]["liquidation_flag"]) is True

    wide = atr_bars([100.0] * 5, range_width=2.0)
    result2 = _run(wide, _pulse_signals(5, {0: LONG}), risk=risk)
    assert bool(result2.trades.iloc[0]["liquidation_flag"]) is False


def test_resample_utc_aligns_bars() -> None:
    frame = pd.DataFrame(
        {
            "ts": [BASE_TS + i * 900_000 for i in range(8)],
            "open": [1, 2, 3, 4, 5, 6, 7, 8],
            "high": [2, 3, 4, 5, 6, 7, 8, 9],
            "low": [0, 1, 2, 3, 4, 5, 6, 7],
            "close": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
            "volume": [1] * 8,
        }
    )
    hourly = resample_utc(frame, 3_600_000)
    assert len(hourly) == 2
    assert hourly["ts"].iloc[0] == BASE_TS
    assert hourly["open"].iloc[0] == 1
    assert hourly["high"].iloc[0] == 5
    assert hourly["low"].iloc[0] == 0
    assert hourly["close"].iloc[0] == 4.5
    assert hourly["volume"].iloc[0] == 4


# ------------------------------------------------------- strategy causality


def test_strategy_signals_prefix_invariant_and_future_shuffle() -> None:
    rng = np.random.default_rng(19)
    n = 900
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, size=n)))
    frame = pd.DataFrame(
        {
            "ts": [BASE_TS + i * 900_000 for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100, 1000, size=n),
        }
    )
    cfg = SRConfig(left=3, right=3, use_htf=True, use_prev_levels=True, use_round=True)
    strategy = SRPerpStrategy()
    risk = strategy.default_risk()

    full_feats = build_feature_frame(frame, cfg)
    full_sig = strategy.generate_signals(full_feats, risk=risk)

    prefix_feats = build_feature_frame(frame.iloc[:750].reset_index(drop=True), cfg)
    prefix_sig = strategy.generate_signals(prefix_feats, risk=risk)

    shuffled = frame.copy()
    cut = 750
    future = shuffled.iloc[cut:].copy()
    future["open"] = future["open"].to_numpy()[::-1]
    future["high"] = future["high"].to_numpy()[::-1]
    future["low"] = future["low"].to_numpy()[::-1]
    future["close"] = future["close"].to_numpy()[::-1]
    shuffled.iloc[cut:] = future
    shuffled_sig = strategy.generate_signals(build_feature_frame(shuffled, cfg), risk=risk)

    limit_n = 700
    assert np.array_equal(
        full_sig.position.iloc[:limit_n].to_numpy(),
        prefix_sig.position.iloc[:limit_n].to_numpy(),
    )
    assert np.array_equal(
        full_sig.position.iloc[:limit_n].to_numpy(),
        shuffled_sig.position.iloc[:limit_n].to_numpy(),
    )
    for field in ("stop_price", "target_price", "limit_price", "level_price", "level_strength"):
        a = getattr(full_sig, field).iloc[:limit_n].to_numpy(dtype="float64")
        b = getattr(prefix_sig, field).iloc[:limit_n].to_numpy(dtype="float64")
        c = getattr(shuffled_sig, field).iloc[:limit_n].to_numpy(dtype="float64")
        assert np.allclose(a, b, equal_nan=True), field
        assert np.allclose(a, c, equal_nan=True), field
    for field in ("level_type", "setup_type"):
        a = getattr(full_sig, field).iloc[:limit_n].astype(str).tolist()
        b = getattr(prefix_sig, field).iloc[:limit_n].astype(str).tolist()
        c = getattr(shuffled_sig, field).iloc[:limit_n].astype(str).tolist()
        assert a == b, field
        assert a == c, field


def test_market_entry_fills_on_next_bar_open() -> None:
    opens = [100.0, 101.25, 102.0, 103.0, 104.0, 105.0]
    frame = atr_bars([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], range_width=1.0, opens=opens)
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=3,
        signal_exit_enabled=False,
        limit_entry=False,
    )
    result = _run(frame, _pulse_signals(6, {0: LONG}), risk=risk)
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["entry_ts"] == frame["ts"].iloc[1]
    assert trade["entry_price"] == pytest.approx(opens[1])
