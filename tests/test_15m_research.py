"""Tests for the 15_min_trade research controls (cost gate, exits, execution, regime).

All fixtures use ``atr_n=1`` so ATR is exactly 1.0 and every level is exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.strategies.base import FLAT, LONG, SHORT, Candidate, RiskParams, Signals, Strategy
from conftest import DAY_MS, atr_bars, flat_signals

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _run(frame, signals, *, risk, costs=ZERO_COST):
    return run_backtest(frame, signals, risk=risk, costs=costs, interval_ms=DAY_MS, perp=False)


def _hold(n: int, side: int) -> Signals:
    return flat_signals(n, dict.fromkeys(range(n), side))


def test_step1_new_fields_default_to_old_behaviour() -> None:
    risk = RiskParams()
    assert risk.long_only is False
    assert risk.max_cost_r == 0.0
    assert risk.min_stop_pct == 0.0
    assert risk.min_stop_atr == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_cost_r": -0.1},
        {"min_stop_pct": -0.01},
        {"min_stop_atr": -1.0},
        {"max_cost_r": float("nan")},
    ],
)
def test_step1_invalid_values_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        RiskParams(**kwargs)


def test_cost_gate_skips_entries_above_max_cost_r() -> None:
    """ATR=1, stop=2 -> stop distance 2 on price 100. 200bp round-trip cost
    equals 2.0 in price, so cost is 1.0R. A 0.15R cap refuses every entry."""
    frame = atr_bars([100.0] * 10)
    costly = Costs(taker_fee_bps=100.0, maker_fee_bps=100.0, slippage_bps=0.0, funding_enabled=False)
    base = dict(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    refused = _run(frame, _hold(10, LONG), risk=RiskParams(max_cost_r=0.15, **base), costs=costly)
    assert refused.trades.empty
    assert refused.cost_gate_skips >= 1

    allowed = _run(frame, _hold(10, LONG), risk=RiskParams(max_cost_r=0.0, **base), costs=costly)
    assert not allowed.trades.empty
    assert allowed.cost_gate_skips == 0


def test_min_stop_pct_and_atr_floors_skip_tight_stops() -> None:
    frame = atr_bars([100.0] * 10)
    base = dict(atr_n=1, stop_atr=1.0, take_profit_atr=4.0, max_holding_bars=100)
    # Stop distance is 1.0 = 1% of price = 1 ATR.
    assert _run(
        frame, _hold(10, LONG), risk=RiskParams(min_stop_pct=0.02, **base)
    ).trades.empty
    assert _run(
        frame, _hold(10, LONG), risk=RiskParams(min_stop_pct=0.0101, **base)
    ).trades.empty
    assert not _run(
        frame, _hold(10, LONG), risk=RiskParams(min_stop_pct=0.01, **base)
    ).trades.empty
    assert _run(
        frame, _hold(10, LONG), risk=RiskParams(min_stop_atr=1.5, **base)
    ).trades.empty
    assert not _run(
        frame, _hold(10, LONG), risk=RiskParams(min_stop_atr=0.5, **base)
    ).trades.empty


def test_long_only_refuses_short_entries_but_allows_longs() -> None:
    frame = atr_bars([100.0] * 12)
    base = dict(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    shorts = _run(frame, _hold(12, SHORT), risk=RiskParams(long_only=True, **base))
    assert shorts.trades.empty
    longs = _run(frame, _hold(12, LONG), risk=RiskParams(long_only=True, **base))
    assert not longs.trades.empty
    # Long-only still closes a long on a flat/short desired signal.
    mapping = {**dict.fromkeys(range(3), LONG), **dict.fromkeys(range(3, 12), SHORT)}
    flipped = _run(frame, flat_signals(12, mapping), risk=RiskParams(long_only=True, **base))
    assert len(flipped.trades) == 1
    assert int(flipped.trades.iloc[0]["side"]) == LONG
    assert flipped.trades.iloc[0]["exit_reason"] == "signal"


# ---------------------------------------------------------------- step 2 exits


def test_step2_new_fields_default_to_old_behaviour() -> None:
    risk = RiskParams()
    assert risk.min_hold_bars == 0
    assert risk.signal_exit_enabled is True


def test_min_hold_bars_delays_signal_exit() -> None:
    frame = atr_bars([100.0] * 15)
    mapping = {0: LONG, 1: LONG, **dict.fromkeys(range(2, 15), FLAT)}
    base = dict(atr_n=1, stop_atr=100.0, take_profit_atr=0.0, max_holding_bars=100)
    plain = _run(frame, flat_signals(15, mapping), risk=RiskParams(**base))
    assert int(plain.trades.iloc[0]["bars_held"]) == 2  # entered bar 1, exit bar 3

    delayed = _run(
        frame, flat_signals(15, mapping), risk=RiskParams(min_hold_bars=4, **base)
    )
    trade = delayed.trades.iloc[0]
    assert trade["exit_reason"] == "signal"
    assert int(trade["bars_held"]) == 4  # earliest allowed bar
    assert int(trade["exit_ts"]) == int(frame["ts"].iloc[5])


def test_stop_still_fires_before_min_hold_bars() -> None:
    lows = [99.5] * 10
    lows[3] = 95.0  # stop is at 98 (2 ATR below entry at bar 1)
    frame = atr_bars([100.0] * 10, lows=lows)
    mapping = {0: LONG, **dict.fromkeys(range(1, 10), FLAT)}
    risk = RiskParams(
        atr_n=1, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=100, min_hold_bars=8
    )
    result = _run(frame, flat_signals(10, mapping), risk=risk)
    assert len(result.trades) == 1
    assert result.trades.iloc[0]["exit_reason"] == "stop"
    assert int(result.trades.iloc[0]["bars_held"]) == 2


def test_signal_exit_disabled_uses_trailing_stop_alternative() -> None:
    prices = [100.0 + 0.5 * i for i in range(9)] + [
        104.0 - 0.5 * i for i in range(1, 9)
    ]
    frame = atr_bars(prices)
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        trail_atr=2.0,
        signal_exit_enabled=False,
    )
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "trail"
    assert float(trade["gross_r"]) == pytest.approx(1.0)

    # Without the trail, disabling the signal exit holds to end_of_data even
    # when the strategy's desired position goes flat.
    mapping = {0: LONG, **dict.fromkeys(range(1, 12), FLAT)}
    frame2 = atr_bars([100.0] * 12)
    no_signal = RiskParams(
        atr_n=1,
        stop_atr=100.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        signal_exit_enabled=False,
    )
    held = _run(frame2, flat_signals(12, mapping), risk=no_signal)
    assert held.trades.iloc[0]["exit_reason"] == "end_of_data"
    with_signal = _run(
        frame2,
        flat_signals(12, mapping),
        risk=RiskParams(
            atr_n=1, stop_atr=100.0, take_profit_atr=0.0, max_holding_bars=100
        ),
    )
    assert with_signal.trades.iloc[0]["exit_reason"] == "signal"


# ----------------------------------------------------------- step 3 execution


def test_costs_maker_taker_and_slippage_models() -> None:
    costs = Costs(taker_fee_bps=6.0, maker_fee_bps=2.0, slippage_bps=5.0)
    assert costs.entry_fee_rate(maker=False) == pytest.approx(0.0006)
    assert costs.entry_fee_rate(maker=True) == pytest.approx(0.0002)
    assert costs.slippage_rate_at(price=100.0) == pytest.approx(0.0005)

    atr_costs = Costs(
        slippage_model="atr", slippage_atr_frac=0.5, taker_fee_bps=0.0, maker_fee_bps=0.0
    )
    assert atr_costs.slippage_rate_at(price=100.0, atr=2.0) == pytest.approx(0.01)
    range_costs = Costs(
        slippage_model="range", slippage_range_frac=0.25, taker_fee_bps=0.0, maker_fee_bps=0.0
    )
    assert range_costs.slippage_rate_at(price=100.0, high=102.0, low=100.0) == pytest.approx(
        0.005
    )
    with pytest.raises(ValueError):
        Costs(slippage_model="unknown")
    with pytest.raises(ValueError):
        Costs(slippage_atr_frac=-0.1)


def test_limit_entry_fills_only_through_limit_and_uses_maker_fee() -> None:
    n = 12
    lows = [99.5] * n
    lows[1] = 98.0  # trades through the 99.0 buy limit on the first active bar
    frame = atr_bars([100.0] * n, lows=lows)
    position = Signals(
        pd.Series([LONG] * n, dtype="int8"),
        limit_price=pd.Series([99.0] * n, dtype="float64"),
    )
    costs = Costs(
        taker_fee_bps=10.0,
        maker_fee_bps=1.0,
        slippage_bps=0.0,
        funding_enabled=False,
    )
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        limit_entry=True,
        limit_timeout_bars=3,
    )
    result = _run(frame, position, risk=risk, costs=costs)
    assert result.limit_orders_placed == 1
    assert result.limit_orders_filled == 1
    trade = result.trades.iloc[0]
    assert trade["entry_ts"] == frame["ts"].iloc[1]
    assert float(trade["entry_price"]) == pytest.approx(99.0)
    # Maker fee on entry (1bp) + taker fee on exit (10bp), stop distance 2.
    expected_fees_r = (99.0 * 0.0001 + 100.0 * 0.001) / 2.0
    assert float(trade["fees_r"]) == pytest.approx(expected_fees_r)


def test_limit_entry_times_out_and_does_not_rearm_until_signal_resets() -> None:
    n = 12
    frame = atr_bars([100.0] * n)  # lows 99.5 never trade through the 99.0 limit
    position = Signals(
        pd.Series([LONG] * n, dtype="int8"),
        limit_price=pd.Series([99.0] * n, dtype="float64"),
    )
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        limit_entry=True,
        limit_timeout_bars=2,
    )
    result = _run(frame, position, risk=risk)
    assert result.trades.empty
    assert result.limit_orders_placed == 1
    assert result.limit_orders_expired == 1


def test_limit_entry_uses_conservative_limit_price_on_a_gap() -> None:
    n = 10
    lows = [99.5] * n
    lows[1] = 96.5
    frame = atr_bars(
        [100.0] * n,
        opens=[100.0, 97.0] + [100.0] * (n - 2),
        lows=lows,
    )
    position = Signals(
        pd.Series([LONG] * n, dtype="int8"),
        limit_price=pd.Series([99.0] * n, dtype="float64"),
    )
    risk = RiskParams(
        atr_n=1,
        stop_atr=5.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        limit_entry=True,
        limit_timeout_bars=3,
    )
    result = _run(frame, position, risk=risk)
    assert not result.trades.empty
    assert float(result.trades.iloc[0]["entry_price"]) == pytest.approx(99.0)


def test_volatility_slippage_scales_with_atr() -> None:
    frame = atr_bars([100.0] * 10, range_width=2.0)
    costs = Costs(
        taker_fee_bps=0.0,
        maker_fee_bps=0.0,
        slippage_bps=0.0,
        funding_enabled=False,
        slippage_model="atr",
        slippage_atr_frac=0.5,
    )
    risk = RiskParams(atr_n=1, stop_atr=10.0, take_profit_atr=0.0, max_holding_bars=100)
    result = _run(frame, _hold(10, LONG), risk=risk, costs=costs)
    trade = result.trades.iloc[0]
    # ATR=2 on price 100 -> 0.5*2/100 = 1% adverse slippage on entry.
    assert float(trade["entry_price"]) == pytest.approx(101.0)
    assert float(trade["slippage_r"]) > 0


# --------------------------------------------------------------- step 4 regime


def test_regime_filters_are_causal_and_directional() -> None:
    from bot.strategies.fifteen_min import regime_filters

    n = 80
    rising = [100.0 + 0.5 * i for i in range(n)]
    frame_up = atr_bars(rising, range_width=1.0)
    risk = RiskParams(htf_ema_bars=10, htf_slope_bars=3)
    long_up, short_up, vol_ok = regime_filters(frame_up, risk)
    assert bool(long_up[-1]) is True
    assert bool(short_up[-1]) is False
    assert bool(vol_ok[-1]) is True

    falling = [100.0 - 0.5 * i for i in range(n)]
    frame_down = atr_bars(falling, range_width=1.0)
    long_down, short_down, _ = regime_filters(frame_down, risk)
    assert bool(long_down[-1]) is False
    assert bool(short_down[-1]) is True

    # Causality: truncating the frame cannot change the earlier labels.
    prefix = regime_filters(frame_up.iloc[:40].reset_index(drop=True), risk)
    assert np.array_equal(long_up[:40], prefix[0])


def test_min_volatility_filter_rejects_quiet_bars() -> None:
    from bot.strategies.fifteen_min import regime_filters

    n = 40
    quiet = atr_bars([100.0] * n, range_width=0.1)
    risk = RiskParams(atr_n=1, min_vol_pct=0.005)  # ATR/close = 0.001 < 0.005
    _, _, vol_ok = regime_filters(quiet, risk)
    assert not bool(vol_ok[-1])

    loud = atr_bars([100.0] * n, range_width=1.0)  # ATR/close = 0.01
    _, _, vol_ok_loud = regime_filters(loud, risk)
    assert bool(vol_ok_loud[-1])


def test_min_adx_chop_filter_blocks_ranging_bars() -> None:
    from bot.strategies.fifteen_min import regime_filters

    n = 80
    # Alternating up/down bars: directional movement is low, ADX stays low.
    chop = [100.0 + (0.5 if i % 2 == 0 else 0.0) for i in range(n)]
    frame_chop = atr_bars(chop, range_width=1.0)
    _, _, vol_ok_chop = regime_filters(frame_chop, RiskParams(min_adx=25.0, adx_n=14))
    assert not bool(vol_ok_chop[-1])

    trend = [100.0 + 0.5 * i for i in range(n)]
    frame_trend = atr_bars(trend, range_width=1.0)
    _, _, vol_ok_trend = regime_filters(frame_trend, RiskParams(min_adx=25.0, adx_n=14))
    assert bool(vol_ok_trend[-1])


def test_regime_column_is_populated_in_walk_forward() -> None:
    from bot.validation.walkforward import WalkForwardConfig, walk_forward

    class AlwaysLong(Strategy):
        name = "test_always_long"

        @classmethod
        def param_specs(cls):
            return ()

        def generate_signals(self, df, *, risk=None):
            return Signals(pd.Series([LONG] * len(df), dtype="int8"))

    n = 400
    closes = [100.0 + 0.05 * i + 2.0 * np.sin(i / 8.0) for i in range(n)]
    frame = atr_bars(closes, range_width=1.5)
    candidate = Candidate(AlwaysLong())
    wf = WalkForwardConfig(train_bars=150, test_bars=100, step_bars=100, min_train_trades=1)
    result = walk_forward(
        frame,
        [candidate],
        interval="1D",
        costs=ZERO_COST,
        perp=False,
        cfg=wf,
    )
    assert not result.trades.empty
    assert (result.trades["regime"].astype(str) != "").all()
    assert set(result.trades["regime"]).issubset({"bull", "bear", "sideways"})


# -------------------------------------------------------------- step 5 cooldown


@pytest.mark.parametrize("cooldown", [0, 4, 8, 16])
def test_cooldown_bars_are_enforced_after_every_exit(cooldown: int) -> None:
    frame = atr_bars([100.0] * 120)
    risk = RiskParams(
        atr_n=1,
        stop_atr=100.0,
        take_profit_atr=0.0,
        max_holding_bars=2,
        cooldown_bars=cooldown,
    )
    result = _run(frame, _hold(120, LONG), risk=risk)
    assert len(result.trades) >= 2
    exits = result.trades["exit_ts"].to_numpy(dtype="float64")
    entries = result.trades["entry_ts"].to_numpy(dtype="float64")
    for exit_ts, entry_ts in zip(exits[:-1], entries[1:], strict=True):
        gap_bars = (entry_ts - exit_ts) / DAY_MS
        assert gap_bars >= cooldown
        if cooldown == 0:
            assert gap_bars >= 1


def test_stop_floor_atr_widens_a_tight_override() -> None:
    frame = atr_bars([100.0] * 10, range_width=1.0)  # ATR = 1.0
    stops = [np.nan, np.nan, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    signals = Signals(
        pd.Series([FLAT, FLAT] + [LONG] * 8, dtype="int8"),
        stop_atr=pd.Series(stops, dtype="float64"),
    )
    base = dict(atr_n=1, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=100)
    narrow = _run(frame, signals, risk=RiskParams(**base))
    assert float(narrow.trades.iloc[0]["risk_per_unit"]) == pytest.approx(0.5)
    widened = _run(
        frame, signals, risk=RiskParams(stop_floor_atr=2.0, **base)
    )
    assert float(widened.trades.iloc[0]["risk_per_unit"]) == pytest.approx(2.0)
    # A floor below the swing stop leaves it untouched.
    untouched = _run(
        frame, signals, risk=RiskParams(stop_floor_atr=0.25, **base)
    )
    assert float(untouched.trades.iloc[0]["risk_per_unit"]) == pytest.approx(0.5)


def test_funding_fallback_charges_longs_and_credits_shorts() -> None:
    frame = atr_bars([100.0] * 30)
    costs = Costs(
        taker_fee_bps=0.0,
        maker_fee_bps=0.0,
        slippage_bps=0.0,
        funding_enabled=True,
        funding_rate_8h_bps=1.0,  # 0.01% per 8h
    )
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=0.0, max_holding_bars=16)
    long_res = run_backtest(
        frame, _hold(30, LONG), risk=risk, costs=costs, interval_ms=DAY_MS, perp=True
    )
    short_res = run_backtest(
        frame, _hold(30, SHORT), risk=risk, costs=costs, interval_ms=DAY_MS, perp=True
    )
    long_trade = long_res.trades.iloc[0]
    short_trade = short_res.trades.iloc[0]
    assert float(long_trade["funding_paid"]) > 0
    assert float(long_trade["funding_r"]) > 0
    assert float(short_trade["funding_paid"]) < 0
    assert float(short_trade["funding_r"]) < 0
    # Spot must never accrue funding even when a fallback rate is configured.
    spot_res = run_backtest(
        frame, _hold(30, LONG), risk=risk, costs=costs, interval_ms=DAY_MS, perp=False
    )
    assert float(spot_res.trades.iloc[0]["funding_r"]) == 0.0


def test_walk_forward_fixed_parameters_mode_runs_every_fold() -> None:
    from bot.validation.walkforward import WalkForwardConfig, walk_forward

    class AlwaysLong(Strategy):
        name = "test_always_long_fixed"

        @classmethod
        def param_specs(cls):
            return ()

        def generate_signals(self, df, *, risk=None):
            return Signals(pd.Series([LONG] * len(df), dtype="int8"))

    n = 500
    frame = atr_bars([100.0 + 0.05 * i for i in range(n)], range_width=1.5)
    candidate = Candidate(AlwaysLong())
    wf = WalkForwardConfig(
        train_bars=150,
        test_bars=100,
        step_bars=100,
        min_train_trades=999,
        fixed_parameters=True,
    )
    result = walk_forward(
        frame, [candidate], interval="1D", costs=ZERO_COST, perp=False, cfg=wf
    )
    assert len(result.folds) == 3
    assert all(f.test_trades >= 1 for f in result.folds)
    assert all(f.chosen == candidate.key for f in result.folds)


# ------------------------------------------------------- step 4 partial exit


def test_partial_exit_takes_half_at_1r_and_trails_remainder() -> None:
    n = 10
    prices = [100.0, 100.0, 102.0, 104.0, 104.0, 104.0, 104.0, 104.0, 104.0, 104.0]
    highs = [100.5, 100.5, 103.0, 105.0] + [104.5] * 6
    lows = [99.5, 99.5, 101.0, 102.5] + [103.5] * 6
    opens = [100.0, 100.0, 101.0, 103.0] + [104.0] * 6
    frame = atr_bars(
        prices, range_width=1.0, opens=opens, highs=highs, lows=lows
    )
    mapping = {**dict.fromkeys(range(4), LONG), **dict.fromkeys(range(4, n), FLAT)}
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        partial_exit_r=1.0,
        partial_exit_fraction=0.5,
    )
    result = _run(frame, flat_signals(n, mapping), risk=risk)
    trade = result.trades.iloc[0]
    # 50% at +1R (102), 50% at 104 (+2R) -> weighted gross 1.5R.
    assert float(trade["gross_r"]) == pytest.approx(1.5)
    assert float(trade["r_multiple"]) == pytest.approx(1.5)
    assert float(trade["bars_held"]) == 4

    # With costs the partial's fees and slippage are included in the trade.
    costly = Costs(taker_fee_bps=6.0, maker_fee_bps=2.0, slippage_bps=5.0, funding_enabled=False)
    res_cost = _run(frame, flat_signals(n, mapping), risk=risk, costs=costly)
    ct = res_cost.trades.iloc[0]
    assert float(ct["fees_r"]) > 0
    assert float(ct["slippage_r"]) > 0
    assert float(ct["r_multiple"]) == pytest.approx(
        float(ct["gross_r"]) - float(ct["fees_r"]), abs=1e-9
    )


def test_partial_exit_moves_stop_to_breakeven_same_bar() -> None:
    n = 8
    frame = atr_bars(
        [100.0, 100.0, 101.0, 101.0, 101.0, 101.0, 101.0, 101.0],
        range_width=1.0,
        opens=[100.0, 100.0, 100.0, 101.0, 101.0, 101.0, 101.0, 101.0],
        highs=[100.5, 100.5, 103.0, 101.5, 101.5, 101.5, 101.5, 101.5],
        lows=[99.5, 99.5, 99.5, 100.5, 100.5, 100.5, 100.5, 100.5],
    )
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=0.0,
        max_holding_bars=100,
        partial_exit_r=1.0,
        partial_exit_fraction=0.5,
    )
    result = _run(frame, _hold(n, LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "partial_be"
    # Half banked +1R, half exited at breakeven (0R) -> 0.5R gross.
    assert float(trade["gross_r"]) == pytest.approx(0.5)


# ------------------------------------------- step 5 frequency and quality


def test_max_trades_per_day_caps_entries() -> None:
    interval = 3_600_000  # 1H bars -> 24 bars per UTC day
    n = 72
    frame = atr_bars([100.0] * n, interval_ms=interval)
    risk = RiskParams(
        atr_n=1,
        stop_atr=100.0,
        take_profit_atr=0.0,
        max_holding_bars=1,
        max_trades_per_day=1,
    )
    result = _run(frame, _hold(n, LONG), risk=risk)
    assert len(result.trades) >= 2
    days = (result.trades["entry_ts"].to_numpy(dtype="float64") // DAY_MS).astype(int)
    counts = pd.Series(days).value_counts()
    assert int(counts.max()) == 1


def test_setup_score_threshold_filters_entries_and_records_score() -> None:
    n = 10
    frame = atr_bars([100.0] * n)
    position = pd.Series([LONG] * n, dtype="int8")
    base = dict(atr_n=1, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=100)
    low = Signals(position, score=pd.Series([1.0] * n, dtype="float64"))
    assert _run(frame, low, risk=RiskParams(min_setup_score=2.0, **base)).trades.empty
    high = Signals(position, score=pd.Series([3.5] * n, dtype="float64"))
    allowed = _run(frame, high, risk=RiskParams(min_setup_score=2.0, **base))
    assert not allowed.trades.empty
    assert float(allowed.trades.iloc[0]["setup_score"]) == pytest.approx(3.5)


def test_session_filter_restricts_entry_hours() -> None:
    interval = 3_600_000
    frame = atr_bars([100.0] * 12, interval_ms=interval)  # starts 00:00 UTC
    base = dict(atr_n=1, stop_atr=2.0, take_profit_atr=0.0, max_holding_bars=100)
    # First possible entry is bar 1 = 01:00 UTC.
    allowed = _run(
        frame, _hold(12, LONG), risk=RiskParams(session_hours=(1,), **base)
    )
    assert not allowed.trades.empty
    blocked = _run(
        frame, _hold(12, LONG), risk=RiskParams(session_hours=(23,), **base)
    )
    assert blocked.trades.empty


def test_htf_columns_are_causal_and_directional() -> None:
    from bot.strategies.fifteen_min import attach_htf_bias, regime_filters

    n_15 = 400
    ts15 = [i * 900_000 for i in range(n_15)]
    close15 = [100.0 + 0.01 * i for i in range(n_15)]
    frame15 = pd.DataFrame(
        {
            "ts": ts15,
            "open": close15,
            "high": [c + 0.5 for c in close15],
            "low": [c - 0.5 for c in close15],
            "close": close15,
            "volume": [1.0] * n_15,
        }
    )
    n_1h = 120
    ts1h = [i * 3_600_000 for i in range(n_1h)]
    close1h = [100.0 + 0.05 * i for i in range(n_1h)]
    frame1h = pd.DataFrame(
        {
            "ts": ts1h,
            "open": close1h,
            "high": [c + 0.5 for c in close1h],
            "low": [c - 0.5 for c in close1h],
            "close": close1h,
            "volume": [1.0] * n_1h,
        }
    )
    attached = attach_htf_bias(
        frame15, frame1h, htf_interval_ms=3_600_000, ema_bars=5, slope_bars=2
    )
    assert {"htf_long_ok", "htf_short_ok", "htf_adx", "htf_bias"} <= set(attached.columns)
    assert bool(attached["htf_long_ok"].iloc[-1]) is True
    assert bool(attached["htf_short_ok"].iloc[-1]) is False
    # Prefix causality: truncating the 15m frame cannot change earlier labels.
    prefix = attach_htf_bias(
        frame15.iloc[:200].reset_index(drop=True),
        frame1h,
        htf_interval_ms=3_600_000,
        ema_bars=5,
        slope_bars=2,
    )
    assert np.array_equal(
        attached["htf_long_ok"].iloc[:200].to_numpy(),
        prefix["htf_long_ok"].to_numpy(),
    )
    # The first 15m bars cannot see an HTF bar that has not closed yet.
    early = attach_htf_bias(
        frame15.iloc[:2].reset_index(drop=True),
        frame1h,
        htf_interval_ms=3_600_000,
        ema_bars=5,
        slope_bars=2,
    )
    assert not bool(early["htf_long_ok"].iloc[0])

    risk = RiskParams(htf_use_columns=True)
    long_ok, short_ok, _ = regime_filters(attached, risk)
    assert bool(long_ok[-1]) is True
    assert bool(short_ok[-1]) is False

    falling = attach_htf_bias(
        frame15,
        frame1h.assign(
            close=[300.0 - 0.5 * i for i in range(n_1h)],
            high=[300.5 - 0.5 * i for i in range(n_1h)],
            low=[299.5 - 0.5 * i for i in range(n_1h)],
            open=[300.0 - 0.5 * i for i in range(n_1h)],
        ),
        htf_interval_ms=3_600_000,
        ema_bars=5,
        slope_bars=2,
    )
    long_ok_d, short_ok_d, _ = regime_filters(falling, risk)
    assert bool(long_ok_d[-1]) is False
    assert bool(short_ok_d[-1]) is True
