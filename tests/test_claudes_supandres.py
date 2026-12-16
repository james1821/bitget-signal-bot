"""Tests for the Claudes_SupandRes dynamic S/R strategy and its engine hooks."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.backtest.runner import run_candidate
from bot.strategies import STRATEGIES, get_strategy
from bot.strategies.base import LONG, Candidate, RiskParams, Signals
from bot.strategies.claudes_supandres import ClaudesSupandRes
from conftest import BASE_TS, make_frame

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _pulse_signals(n: int, triggers: dict[int, int], **kwargs) -> Signals:
    pos = [0] * n
    for idx, side in triggers.items():
        pos[idx] = side
    return Signals(pd.Series(pos, dtype="int8"), **kwargs)


def _intraday_frame(n: int = 1200, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.0015, size=n)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0008, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0008, size=n)))
    return pd.DataFrame(
        {
            "ts": [BASE_TS + i * 900_000 for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100, 1000, size=n),
        }
    )


def test_strategy_is_registered_with_dynamic_defaults() -> None:
    assert "Claudes_SupandRes" in STRATEGIES
    cls = get_strategy("Claudes_SupandRes")
    assert cls.name == "Claudes_SupandRes"
    risk = cls.default_risk()
    assert risk.limit_entry is True
    assert risk.limit_require_through is True
    assert risk.signal_exit_enabled is False
    assert risk.dynamic_trail_after_r == pytest.approx(1.0)
    assert risk.target_maker_exit is True
    assert risk.max_cost_r == 0.0  # strategy applies its own cost gate


def test_strategy_arrays_are_causal_mid_hour_cut_and_future_shuffle() -> None:
    frame = _intraday_frame(1200, seed=19)
    strategy = ClaudesSupandRes()
    full = strategy.generate_signals(frame)

    cut = 613  # deliberately mid-hour to test complete-bucket resampling
    prefix = strategy.generate_signals(frame.iloc[:cut].reset_index(drop=True))

    shuffled = frame.copy()
    future = shuffled.iloc[cut:].copy()
    for col in ("open", "high", "low", "close"):
        future[col] = future[col].to_numpy()[::-1]
    shuffled.iloc[cut:] = future
    after = strategy.generate_signals(shuffled)

    numeric_fields = (
        "position",
        "stop_price",
        "target_price",
        "limit_price",
        "score",
        "level_price",
        "level_strength",
        "dynamic_stop_long",
        "dynamic_stop_short",
        "dynamic_target_long",
        "dynamic_target_short",
    )
    for field in numeric_fields:
        a = getattr(full, field).iloc[:cut].to_numpy(dtype="float64")
        b = getattr(prefix, field).to_numpy(dtype="float64")
        c = getattr(after, field).iloc[:cut].to_numpy(dtype="float64")
        assert np.allclose(a, b, equal_nan=True), field
        assert np.allclose(a, c, equal_nan=True), field
    for field in ("level_type", "setup_type", "regime"):
        a = getattr(full, field).iloc[:cut].astype(str).tolist()
        b = getattr(prefix, field).astype(str).tolist()
        c = getattr(after, field).iloc[:cut].astype(str).tolist()
        assert a == b, field
        assert a == c, field


def test_dynamic_target_is_retargeted_and_target_exit_uses_maker_fee() -> None:
    # Signal on bar 0; entry bar 1 open=100; initial target 120 is replaced by
    # the dynamic target 108 computed at bar 1's close, hit on bar 2.
    frame = make_frame(
        [100.0, 100.0, 105.0, 100.0, 100.0],
        opens=[100.0, 100.0, 100.0, 100.0, 100.0],
        highs=[101.0, 101.0, 109.0, 101.0, 101.0],
        lows=[99.0, 99.0, 99.0, 99.0, 99.0],
    )
    n = len(frame)
    stop = pd.Series([95.0] + [np.nan] * (n - 1))
    target = pd.Series([120.0] + [np.nan] * (n - 1))
    dyn_target = pd.Series([np.nan, 108.0] + [np.nan] * (n - 2))
    sig = _pulse_signals(
        5,
        {0: LONG},
        stop_price=stop,
        target_price=target,
        dynamic_target_long=dyn_target,
        dynamic_target_short=pd.Series([np.nan] * n),
        dynamic_stop_long=pd.Series([np.nan] * n),
        dynamic_stop_short=pd.Series([np.nan] * n),
    )
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=10,
        signal_exit_enabled=False,
        target_maker_exit=True,
    )
    costs = Costs(taker_fee_bps=6.0, maker_fee_bps=2.0, slippage_bps=0.0, funding_enabled=False)
    result = run_backtest(
        frame, sig, risk=risk, costs=costs, interval_ms=86_400_000, perp=False
    )
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "target"
    assert trade["exit_price"] == pytest.approx(108.0)
    assert trade["target_price"] == pytest.approx(120.0)  # initial target recorded
    expected_fees = (100.0 * 0.0006 + 108.0 * 0.0002) / 5.0
    assert trade["fees_r"] == pytest.approx(expected_fees)
    assert trade["slippage_r"] == pytest.approx(0.0)
    path = json.loads(trade["target_path"])
    assert any(abs(float(entry[1]) - 108.0) < 1e-9 for entry in path)


def test_dynamic_trail_ratchets_only_after_threshold_and_never_lowers() -> None:
    frame = make_frame(
        [100.0, 103.0, 105.0, 104.0, 104.0],
        opens=[100.0, 100.0, 103.0, 105.0, 104.0],
        highs=[101.0, 106.0, 106.0, 106.0, 104.0],
        lows=[99.0, 99.0, 103.0, 101.0, 104.0],
    )
    n = len(frame)
    stop = pd.Series([95.0] + [np.nan] * (n - 1))
    target = pd.Series([200.0] + [np.nan] * (n - 1))
    dyn_stop = pd.Series([np.nan, 102.0, 98.0, 104.0, np.nan])
    sig = _pulse_signals(
        5,
        {0: LONG},
        stop_price=stop,
        target_price=target,
        dynamic_stop_long=dyn_stop,
        dynamic_stop_short=pd.Series([np.nan] * n),
        dynamic_target_long=pd.Series([np.nan] * n),
        dynamic_target_short=pd.Series([np.nan] * n),
    )
    risk = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=0.0,
        max_holding_bars=10,
        signal_exit_enabled=False,
        dynamic_trail_after_r=1.0,
    )
    result = run_backtest(
        frame, sig, risk=risk, costs=ZERO_COST, interval_ms=86_400_000, perp=False
    )
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    # Bar 1 high=106 gives +6 excursion vs 5 risk -> trail 102 applies on bar 2.
    # Bar 2 low=103 does not hit 102; bar 2's lower candidate 98 must not lower
    # the ratchet, so bar 3 low=101 exits at 102.
    assert trade["exit_reason"] == "trail"
    assert trade["exit_ts"] == frame["ts"].iloc[3]
    assert trade["exit_price"] == pytest.approx(102.0)

    # Before +1R is reached the dynamic stop must not be applied at all.
    frame2 = make_frame(
        [100.0, 103.0, 103.0, 103.0, 96.0],
        opens=[100.0, 100.0, 103.0, 103.0, 103.0],
        highs=[101.0, 104.0, 104.0, 104.0, 103.0],
        lows=[99.0, 99.0, 101.0, 101.0, 94.0],
    )
    stop2 = pd.Series([95.0] + [np.nan] * (n - 1))
    target2 = pd.Series([200.0] + [np.nan] * (n - 1))
    dyn_stop2 = pd.Series([np.nan, 102.0, 102.0, 102.0, np.nan])
    sig2 = _pulse_signals(
        5,
        {0: LONG},
        stop_price=stop2,
        target_price=target2,
        dynamic_stop_long=dyn_stop2,
        dynamic_stop_short=pd.Series([np.nan] * n),
        dynamic_target_long=pd.Series([np.nan] * n),
        dynamic_target_short=pd.Series([np.nan] * n),
    )
    result2 = run_backtest(
        frame2, sig2, risk=risk, costs=ZERO_COST, interval_ms=86_400_000, perp=False
    )
    assert len(result2.trades) == 1
    trade2 = result2.trades.iloc[0]
    assert trade2["exit_reason"] == "stop"
    assert trade2["exit_price"] == pytest.approx(95.0)


def test_strategy_backtest_emits_trades_and_metadata_on_15m() -> None:
    strategy = ClaudesSupandRes()
    risk = strategy.risk_for_params(strategy.params)
    costs = strategy.costs_from_params(strategy.params, funding_enabled=True)
    trades = None
    for seed in range(20):
        frame = _intraday_frame(3000, seed=seed)
        result = run_candidate(
            frame,
            Candidate(strategy, risk),
            interval="15m",
            costs=costs,
            perp=True,
        )
        if len(result.result.trades):
            trades = result.result.trades
            break
    assert trades is not None and len(trades) > 0
    assert set(trades["exit_reason"]) <= {"stop", "trail", "target", "timeout", "end_of_data"}
    assert set(trades["setup_type"]) <= {"reject", "retest"}
    assert set(trades["regime"]) <= {"bull", "bear", "neutral"}
    assert np.isfinite(trades["target_price"]).all()
    assert np.isfinite(trades["level_price"]).all()
    assert np.allclose(
        trades["r_multiple"],
        trades["gross_r"] - trades["fees_r"] - trades["funding_r"],
    )
