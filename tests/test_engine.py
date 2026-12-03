"""Backtest engine tests.

These pin the execution model, because every number the gate later relies on
depends on these rules being exactly right:

* a signal at bar t fills at bar t+1's open (no look-ahead, no same-bar fill)
* stops/targets are checked on later bars only
* when both levels are inside one bar's range, the pessimistic priority wins
* a gap through the stop fills at the open, not at the stop price
* costs are always deducted, and funding accrues only on perpetuals

Fixtures use `atr_bars`, which guarantees ATR == 1.0 so stop and target levels
are exact integers rather than incidental floating point.

Note the engine's deliberate refusal: if ATR is not yet known (warm-up) or is
zero, no position is opened, because a stop could not be placed honestly.

The desired position is a *state*: a single-bar signal is closed again on the
next bar. Exit tests therefore hold a constant desired position and let the
stop/target/timeout rules do the closing.
"""

from __future__ import annotations

import numpy as np
import pytest

from bot.backtest.costs import Costs, apply_slippage, funding_pnl
from bot.backtest.engine import run_backtest
from bot.strategies.base import LONG, SHORT, RiskParams
from conftest import DAY_MS, atr_bars, flat_signals

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _risk(stop: float = 1.0, tp: float = 2.0, max_hold: int = 100, atr_n: int = 1) -> RiskParams:
    return RiskParams(atr_n=atr_n, stop_atr=stop, take_profit_atr=tp, max_holding_bars=max_hold)


def _run(frame, signals, *, risk=None, costs=ZERO_COST, perp=False):
    return run_backtest(
        frame, signals, risk=risk or _risk(), costs=costs, interval_ms=DAY_MS, perp=perp
    )


def _hold(n: int, side: int) -> object:
    """A constant desired position across all bars."""
    return flat_signals(n, dict.fromkeys(range(n), side))


# ------------------------------------------------------------- entry timing


def test_signal_fills_at_next_bar_open_not_the_signal_bar() -> None:
    """The defining no-look-ahead property of the engine."""
    prices = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    frame = atr_bars(prices, range_width=1.0)

    signals = flat_signals(len(frame), dict.fromkeys(range(2, len(frame)), LONG))
    result = _run(frame, signals, risk=_risk(stop=100, tp=100))

    assert not result.trades.empty
    trade = result.trades.iloc[0]
    assert trade["entry_ts"] == frame["ts"].iloc[3], "filled on the wrong bar"
    assert trade["entry_price"] == pytest.approx(103.0)


def test_no_trade_when_signal_only_on_final_bar() -> None:
    """A final-bar signal can never be filled: there is no next open."""
    frame = atr_bars([100.0] * 6)
    result = _run(frame, flat_signals(6, {5: LONG}))
    assert result.trades.empty


def test_entry_bar_high_can_reach_target_on_the_same_bar() -> None:
    """Once filled at the open, the entry bar's own range may hit the target."""
    frame = atr_bars([100.0] * 5, highs=[100.5, 100.5, 103.0, 103.0, 103.0])
    # Signal from bar 1, so the fill is bar 2's open: the same bar whose high
    # reaches the target.
    result = _run(
        frame, flat_signals(5, dict.fromkeys(range(1, 5), LONG)), risk=_risk(stop=1.0, tp=2.0)
    )
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "target"
    assert trade["bars_held"] == 0


# --------------------------------------------------------------- exits


def test_stop_loss_is_respected_exactly() -> None:
    """A long whose low pierces the stop exits at the stop price."""
    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        lows=[99.5, 99.5, 99.5, 98.5],  # entry 100, stop 99 -> pierced on bar 3
        highs=[100.5, 100.5, 100.5, 100.5],
    )
    result = _run(frame, _hold(4, LONG), risk=_risk(stop=1.0, tp=10.0))
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(99.0)
    assert trade["gross_r"] == pytest.approx(-1.0)


def test_take_profit_is_respected_exactly() -> None:
    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        lows=[99.5, 99.5, 99.5, 99.5],
        highs=[100.5, 100.5, 100.5, 102.5],  # entry 100, target 102
    )
    result = _run(frame, _hold(4, LONG), risk=_risk(stop=1.0, tp=2.0))
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "target"
    assert trade["exit_price"] == pytest.approx(102.0)
    assert trade["gross_r"] == pytest.approx(2.0)


def test_short_entry_targets_below_and_profits_when_price_falls() -> None:
    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        lows=[99.5, 99.5, 99.5, 97.5],
        highs=[100.5, 100.5, 100.5, 100.5],
    )
    result = _run(frame, _hold(4, SHORT), risk=_risk(stop=1.0, tp=2.0))
    trade = result.trades.iloc[0]
    assert trade["side"] == SHORT
    assert trade["target_price"] == pytest.approx(98.0)
    assert trade["exit_reason"] == "target"
    assert trade["gross_r"] == pytest.approx(2.0)


def test_stop_beats_target_when_both_are_inside_one_bar() -> None:
    """Pessimistic default: a wide bar containing both levels is a loss."""
    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        lows=[99.5, 99.5, 99.5, 90.0],  # contains the 99 stop
        highs=[100.5, 100.5, 100.5, 110.0],  # contains the 102 target
    )
    result = _run(frame, _hold(4, LONG), risk=_risk(stop=1.0, tp=2.0))
    assert result.trades.iloc[0]["exit_reason"] == "stop"


def test_target_priority_is_configurable() -> None:
    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        lows=[99.5, 99.5, 99.5, 90.0],
        highs=[100.5, 100.5, 100.5, 110.0],
    )
    optimistic = RiskParams(
        atr_n=1,
        stop_atr=1.0,
        take_profit_atr=2.0,
        max_holding_bars=100,
        intrabar_priority="target_first",
    )
    result = _run(frame, _hold(4, LONG), risk=optimistic)
    assert result.trades.iloc[0]["exit_reason"] == "target"


def test_gap_through_stop_fills_at_open_not_at_stop() -> None:
    """A gap down must fill worse than the stop level, never better."""
    frame = atr_bars(
        [100.0, 100.0, 100.0, 95.0],
        opens=[100.0, 100.0, 100.0, 95.0],  # opens straight through the 99 stop
        highs=[100.5, 100.5, 100.5, 96.0],
        lows=[99.5, 99.5, 99.5, 94.0],
    )
    result = _run(frame, _hold(4, LONG), risk=_risk(stop=1.0, tp=10.0))
    trade = result.trades.iloc[0]
    assert trade["exit_price"] == pytest.approx(95.0)
    # Losing more than 1R because of the gap is the honest outcome.
    assert trade["gross_r"] < -1.0


def test_time_stop_closes_at_close() -> None:
    frame = atr_bars([100.0 + i for i in range(10)])
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=3)
    result = _run(frame, _hold(10, LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "timeout"
    assert trade["bars_held"] == 3


def test_single_bar_signal_is_closed_again_next_bar() -> None:
    """Position is a state, not a one-bar pulse: the engine de-risks on flat."""
    frame = atr_bars([100.0] * 8)
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=100)
    result = _run(frame, flat_signals(8, {2: LONG}), risk=risk)
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "signal"
    # Entry at bar 3, exit at bar 4 (one bar held).
    assert trade["entry_ts"] == frame["ts"].iloc[3]
    assert trade["exit_ts"] == frame["ts"].iloc[4]
    assert trade["bars_held"] == 1


# ---------------------------------------------------------------- costs


def test_costs_reduce_returns_and_are_reported() -> None:
    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        lows=[99.5, 99.5, 99.5, 99.5],
        highs=[100.5, 100.5, 100.5, 102.5],
    )
    costly = Costs(taker_fee_bps=10.0, maker_fee_bps=10.0, slippage_bps=10.0, funding_enabled=False)

    free = _run(frame, _hold(4, LONG), risk=_risk(stop=1.0, tp=2.0))
    paid = _run(frame, _hold(4, LONG), risk=_risk(stop=1.0, tp=2.0), costs=costly)

    assert paid.trades.iloc[0]["r_multiple"] < free.trades.iloc[0]["r_multiple"]
    assert paid.metrics.fees_paid > 0


def test_slippage_moves_entry_against_the_trader() -> None:
    frame = atr_bars([100.0] * 5)
    costly = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=100.0, funding_enabled=False)
    result = _run(frame, _hold(5, LONG), risk=_risk(stop=100, tp=100), costs=costly)
    # 100bp of adverse slippage on a 100.0 open fills at 101.0.
    assert result.trades.iloc[0]["entry_price"] == pytest.approx(101.0)


def test_funding_is_charged_on_perpetuals_only() -> None:
    frame = atr_bars([100.0] * 8, funding_rate=0.001)  # 10bp per bar
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=5)
    costs = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=True)

    perp = _run(frame, _hold(8, LONG), risk=risk, costs=costs, perp=True)
    spot = _run(frame, _hold(8, LONG), risk=risk, costs=costs, perp=False)

    assert perp.metrics.funding_paid > 0
    assert spot.metrics.funding_paid == 0
    assert perp.trades.iloc[0]["r_multiple"] < spot.trades.iloc[0]["r_multiple"]


# ------------------------------------------------------- bookkeeping


def test_reversed_signal_closes_then_reopens() -> None:
    frame = atr_bars([100.0] * 8)
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=50)
    mapping = {**dict.fromkeys(range(4), LONG), **dict.fromkeys(range(4, 8), SHORT)}
    result = _run(frame, flat_signals(8, mapping), risk=risk)
    assert len(result.trades) == 2
    assert result.trades.iloc[0]["side"] == LONG
    assert result.trades.iloc[0]["exit_reason"] == "signal"
    assert result.trades.iloc[1]["side"] == SHORT


def test_open_position_at_end_is_closed_not_dropped() -> None:
    frame = atr_bars([100.0] * 6)
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=100)
    result = _run(frame, _hold(6, LONG), risk=risk)
    assert len(result.trades) == 1
    assert result.trades.iloc[0]["exit_reason"] == "end_of_data"


def test_no_trade_when_atr_is_nan_during_warmup() -> None:
    """Signals before the ATR warms up must not open a position with a NaN stop."""
    frame = atr_bars(list(np.linspace(100, 110, 40)))
    risk = RiskParams(atr_n=14, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    result = _run(frame, _hold(40, LONG), risk=risk)
    for _, trade in result.trades.iterrows():
        assert np.isfinite(trade["stop_price"])
        assert trade["entry_ts"] > frame["ts"].iloc[13], "entered before ATR existed"


def test_no_position_opened_when_atr_is_zero() -> None:
    """A zero-range market gives no honest stop distance, so we stay flat."""
    frame = atr_bars([100.0] * 6, range_width=0.0)
    result = _run(frame, _hold(6, LONG))
    assert result.trades.empty


def test_signal_length_mismatch_is_rejected() -> None:
    frame = atr_bars([100.0] * 5)
    with pytest.raises(ValueError, match="length"):
        _run(frame, flat_signals(3))


def test_engine_never_records_a_future_exit() -> None:
    frame = atr_bars(list(np.linspace(100, 200, 60)))
    now = int(frame["ts"].max()) + DAY_MS  # one full bar after the last open
    result = run_backtest(
        frame,
        _hold(60, LONG),
        risk=_risk(),
        costs=ZERO_COST,
        interval_ms=DAY_MS,
        now_ms=now,
    )
    assert (result.trades["exit_ts"] <= now).all()


def test_engine_is_deterministic() -> None:
    frame = atr_bars(list(np.linspace(100, 150, 80)))
    mapping = {**dict.fromkeys(range(3, 40), LONG), **dict.fromkeys(range(40, 80), SHORT)}
    signals = flat_signals(80, mapping)
    a = _run(frame, signals)
    b = _run(frame, signals)
    assert a.trades.equals(b.trades)
    assert a.equity.equals(b.equity)


def test_exposure_and_bars_are_reported() -> None:
    frame = atr_bars([100.0] * 10)
    risk = RiskParams(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=4)
    result = _run(frame, _hold(10, LONG), risk=risk)
    assert result.bars == 10
    assert result.exposure_bars > 0
    assert 0 < result.metrics.exposure_pct <= 100


# ---------------------------------------------------------------- helpers


def test_slippage_is_always_adverse() -> None:
    assert apply_slippage(100.0, LONG, opening=True, slippage_rate=0.01) == pytest.approx(101.0)
    assert apply_slippage(100.0, LONG, opening=False, slippage_rate=0.01) == pytest.approx(99.0)
    assert apply_slippage(100.0, SHORT, opening=True, slippage_rate=0.01) == pytest.approx(99.0)
    assert apply_slippage(100.0, SHORT, opening=False, slippage_rate=0.01) == pytest.approx(101.0)


def test_funding_sign_convention() -> None:
    """Positive funding is paid by longs and received by shorts."""
    rates = np.array([0.001, 0.001])
    assert funding_pnl(1000.0, LONG, rates) == pytest.approx(-2.0)
    assert funding_pnl(1000.0, SHORT, rates) == pytest.approx(2.0)


def test_funding_disabled_is_zero() -> None:
    assert funding_pnl(1000.0, LONG, np.array([0.001]), enabled=False) == 0.0


def test_costs_are_positive_by_default() -> None:
    """The default configuration must never be frictionless."""
    default = Costs()
    assert default.entry_cost_rate() > 0
    assert default.round_trip_cost_rate() > default.entry_cost_rate()
