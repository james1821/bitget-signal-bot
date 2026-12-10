"""Tests for the improved exit rules and entry filters (Phase B).

The properties under test are the causal guarantees, because a trailing stop
that reacts to the current bar would be look-ahead bias wearing a risk
management costume:

* the trail level used on bar j depends only on bars < j;
* the stop can only move in the position's favour, never away from it;
* a cooldown delays re-entry; the minimum-edge filter refuses hopeless entries;
* per-bar overrides are read from the SIGNAL bar, never the fill bar.

Fixtures use ``atr_bars`` with ``atr_n=1`` so ATR == 1.0 and every level is an
exact number. ``_hold`` keeps a constant desired position so exits come from
the rules under test, not from the signal going flat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.strategies.base import FLAT, LONG, SHORT, RiskParams, Signals
from conftest import DAY_MS, atr_bars, flat_signals

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _run(frame, signals, *, risk, costs=ZERO_COST):
    return run_backtest(frame, signals, risk=risk, costs=costs, interval_ms=DAY_MS, perp=False)


def _hold(n: int, side: int):
    return flat_signals(n, dict.fromkeys(range(n), side))


# ------------------------------------------------------------- RiskParams


def test_new_fields_default_to_disabled() -> None:
    """Default behaviour must be byte-identical to the historic engine."""
    risk = RiskParams()
    assert risk.trail_atr == 0.0
    assert risk.breakeven_atr == 0.0
    assert risk.cooldown_bars == 0
    assert risk.min_risk_cost_multiple == 0.0
    assert not risk.trailing_enabled
    assert RiskParams.fixed().trail_atr == 0.0


def test_trailing_factories_enable_the_rule() -> None:
    assert RiskParams.trailing().trailing_enabled
    assert RiskParams.breakeven_trailing().trailing_enabled
    trail = RiskParams.trailing(stop_atr=2.0, trail_atr=3.0)
    assert trail.stop_atr == 2.0 and trail.trail_atr == 3.0 and trail.take_profit_atr == 25.0
    be = RiskParams.breakeven_trailing(stop_atr=2.0, trail_atr=3.0, breakeven_atr=1.0)
    assert be.breakeven_atr == 1.0 and be.trail_atr == 3.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trail_atr": -1.0},
        {"breakeven_atr": -0.5},
        {"min_risk_cost_multiple": -1.0},
        {"cooldown_bars": -1},
        {"trail_atr": float("inf")},
        {"breakeven_atr": float("nan")},
    ],
)
def test_invalid_risk_values_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        RiskParams(**kwargs)


def test_signals_rejects_bad_overrides() -> None:
    n = 5
    position = pd.Series([FLAT] * n, dtype="int8")
    with pytest.raises(ValueError, match="length"):
        Signals(position, stop_atr=pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match="positive"):
        Signals(position, stop_atr=pd.Series([1.0, 0.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="positive"):
        Signals(position, take_profit_atr=pd.Series([-2.0] * n))


def test_risk_sets_are_the_named_search_sets() -> None:
    from bot.strategies.base import risk_sets

    sets = risk_sets()
    assert set(sets) == {"fixed_2_4", "trail_3", "be_trail"}
    assert not sets["fixed_2_4"].trailing_enabled
    assert sets["trail_3"].trail_atr == 3.0 and sets["trail_3"].breakeven_atr == 0.0
    assert sets["be_trail"].breakeven_atr == 1.0
    # Same initial stop distance across sets: only the EXIT logic differs.
    assert {r.stop_atr for r in sets.values()} == {2.0}


# ------------------------------------------------------------- trailing stop


def _rising_then_falling(steps: int = 8) -> list[float]:
    """Prices climb 100 -> 104 in 0.5 steps, then fall back 0.5 per bar.

    0.5 steps keep the true range at exactly 1.0 (the bar range), so with
    ``atr_n=1`` ATR is exactly 1.0 on every bar and levels are exact. (1.0
    steps would make true range 1.5 on trending bars and break that.)
    Different step counts reuse the same shape: ``steps`` rises then falls.
    """
    rise = [100.0 + 0.5 * i for i in range(steps + 1)]
    fall = [100.0 + 0.5 * steps - 0.5 * i for i in range(1, steps + 1)]
    return rise + fall


def test_trailing_stop_locks_in_profit_on_a_rise_and_pullback() -> None:
    """Entry is bar 1's open (100.5) because the signal is bar 0. Peak high
    104.5 folds at the end of the peak bar, so from the next bar the trailed
    stop is 102.5 and the falling low crosses it: exit 'trail' at +1.0R
    instead of giving the move back."""
    frame = atr_bars(_rising_then_falling(8))
    risk = RiskParams(
        atr_n=1, stop_atr=2.0, take_profit_atr=100.0, max_holding_bars=100, trail_atr=2.0
    )
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["entry_price"] == pytest.approx(100.5)
    assert trade["exit_reason"] == "trail"
    assert trade["exit_price"] == pytest.approx(102.5)
    assert trade["gross_r"] == pytest.approx(1.0)


def test_fixed_exit_on_the_same_path_stays_at_the_initial_stop() -> None:
    """Control: without trailing, the same path never exits on the pullback
    (the fixed stop is at 98) and the position closes at end_of_data."""
    frame = atr_bars(_rising_then_falling(8))
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=100.0, max_holding_bars=100)
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "end_of_data"
    assert trade["exit_price"] == pytest.approx(100.0)


def test_trailing_stop_never_loosens() -> None:
    """Peak high 103.0 sets the trailed stop at 101.0. A later lower high
    (102.75) must not drag it back down: the final dip exits at 101.0."""
    prices = [100.0, 100.5, 101.0, 101.5, 102.0, 102.5, 102.25, 102.0, 102.25, 101.75, 101.25]
    frame = atr_bars(prices)
    risk = RiskParams(
        atr_n=1, stop_atr=2.0, take_profit_atr=100.0, max_holding_bars=100, trail_atr=2.0
    )
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "trail"
    assert trade["exit_price"] == pytest.approx(101.0)


def test_trailing_stop_is_causal_prefix_property() -> None:
    """Trades fully resolved inside the prefix must be IDENTICAL when the
    series is extended. If bar j's own high could tighten bar j's stop, the
    prefix trade would change when later bars are appended."""
    frame = atr_bars(_rising_then_falling(10))
    risk = RiskParams(
        atr_n=1, stop_atr=2.0, take_profit_atr=100.0, max_holding_bars=100, trail_atr=2.0
    )
    full = _run(frame, _hold(len(frame), LONG), risk=risk)
    prefix_len = 18  # long enough for the trail exit to occur
    prefix = _run(
        frame.iloc[:prefix_len].reset_index(drop=True),
        _hold(prefix_len, LONG),
        risk=risk,
    )
    assert not full.trades.empty and not prefix.trades.empty
    a = full.trades.iloc[0]
    b = prefix.trades.iloc[0]
    assert a["exit_ts"] == b["exit_ts"]
    assert a["exit_price"] == pytest.approx(b["exit_price"])
    assert a["r_multiple"] == pytest.approx(b["r_multiple"])
    # Sanity: the exit really is the trail, not end_of_data in both runs.
    assert a["exit_reason"] == "trail"


def test_short_trailing_stop_mirrors() -> None:
    """Mirror image: entry 99.5, trough low 95.5 sets the trailed stop at
    97.5, and the bounce high touches it for a +1.0R 'trail' exit."""
    fall = [100.0 - 0.5 * i for i in range(9)]
    prices = fall + [96.0 + 0.5 * i for i in range(1, 9)]
    frame = atr_bars(prices)
    risk = RiskParams(
        atr_n=1, stop_atr=2.0, take_profit_atr=100.0, max_holding_bars=100, trail_atr=2.0
    )
    result = _run(frame, _hold(len(frame), SHORT), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["entry_price"] == pytest.approx(99.5)
    assert trade["exit_reason"] == "trail"
    assert trade["exit_price"] == pytest.approx(97.5)
    assert trade["gross_r"] == pytest.approx(1.0)


# ------------------------------------------------------------- breakeven


def test_breakeven_moves_stop_to_entry_after_activation() -> None:
    """Entry 100.5. The high reaches 102.0 (excursion 1.5 >= 1 ATR), so the
    stop moves to the entry price. The shallow 0.25-step dip then touches
    100.5 and exits at breakeven -- before the original 98.5 stop matters."""
    prices = [100.0, 100.5, 101.0, 101.5, 101.25, 101.0, 100.75, 100.25, 99.75]
    frame = atr_bars(prices)
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=100.0,
        max_holding_bars=100,
        breakeven_atr=1.0,
    )
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["entry_price"] == pytest.approx(100.5)
    assert trade["exit_reason"] == "trail"
    assert trade["exit_price"] == pytest.approx(100.5)
    assert trade["gross_r"] == pytest.approx(0.0)


def test_breakeven_does_not_activate_below_threshold() -> None:
    """Excursions that never reach breakeven_atr * ATR must leave the
    original stop untouched: a dip to 99 exits at the fixed 98 stop only if
    it crosses, so here it should run to end_of_data."""
    prices = [100.0, 100.4, 100.2, 99.6, 99.8, 100.1]
    frame = atr_bars(prices)
    risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=100.0,
        max_holding_bars=100,
        breakeven_atr=1.0,
    )
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "end_of_data"


# ------------------------------------------------------------- cooldown


def test_cooldown_blocks_immediate_reentry() -> None:
    """Constant LONG desired position with a tight stop/timeout that exits
    repeatedly. With cooldown_bars=3 the gaps between an exit bar and the
    next entry bar must be >= 3; without cooldown they are 1."""
    frame = atr_bars([100.0] * 40)
    base = dict(atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=2)

    plain = _run(frame, _hold(40, LONG), risk=RiskParams(**base))
    cooled = _run(frame, _hold(40, LONG), risk=RiskParams(cooldown_bars=3, **base))

    assert len(cooled.trades) < len(plain.trades)
    exits = cooled.trades["exit_ts"].to_numpy(dtype="float64")
    entries = cooled.trades["entry_ts"].to_numpy(dtype="float64")
    for exit_ts, entry_ts in zip(exits[:-1], entries[1:], strict=True):
        gap_bars = (entry_ts - exit_ts) / DAY_MS
        assert gap_bars >= 3, f"re-entered after {gap_bars} bars despite cooldown=3"


def test_cooldown_also_delays_reversals() -> None:
    """A reversal signal cannot reopen on the exit bar when a cooldown is
    set: close-then-open on the same bar is exactly the churn being removed."""
    frame = atr_bars([100.0] * 10)
    mapping = {**dict.fromkeys(range(4), LONG), **dict.fromkeys(range(4, 10), SHORT)}
    risk = RiskParams(
        atr_n=1, stop_atr=100.0, take_profit_atr=100.0, max_holding_bars=100, cooldown_bars=2
    )
    result = _run(frame, flat_signals(10, mapping), risk=risk)
    assert len(result.trades) == 2
    close_ts = result.trades.iloc[0]["exit_ts"]
    open_ts = result.trades.iloc[1]["entry_ts"]
    assert (open_ts - close_ts) / DAY_MS >= 2


# ------------------------------------------------------------- min-edge filter


def test_min_edge_refuses_entries_whose_risk_is_below_costs() -> None:
    """ATR=1 on price 100 with 2% round-trip cost (200bp): stop distance
    2.0 = 200bp... exactly at cost. A multiple of 2 needs 400bp of risk, so
    every entry must be refused. With multiple 0 the same setup trades."""
    frame = atr_bars([100.0] * 10)
    costly = Costs(
        taker_fee_bps=100.0, maker_fee_bps=100.0, slippage_bps=0.0, funding_enabled=False
    )
    refused_risk = RiskParams(
        atr_n=1,
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=100,
        min_risk_cost_multiple=2.0,
    )
    refused = _run(frame, _hold(10, LONG), risk=refused_risk, costs=costly)
    assert refused.trades.empty

    allowed = _run(
        frame,
        _hold(10, LONG),
        risk=RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100),
        costs=costly,
    )
    assert not allowed.trades.empty


# ------------------------------------------------------------- per-bar overrides


def _signals_with_overrides(n: int, side: int, mapping: dict[int, int], stops, tps=None):
    position = pd.Series([FLAT] * n, dtype="int8")
    for index, want in mapping.items():
        position.iloc[index] = want
    return Signals(
        position,
        stop_atr=pd.Series(stops, dtype="float64") if stops is not None else None,
        take_profit_atr=pd.Series(tps, dtype="float64") if tps is not None else None,
    )


def test_stop_override_is_read_from_the_signal_bar() -> None:
    """Fill happens at bar 3's open from signal bar 2. The override at bar 2
    is 5.0 ATR and at bar 3 is 0.5 ATR. The recorded stop must use 5.0 --
    proving the fill bar's own override is never consulted."""
    frame = atr_bars([100.0] * 8)
    mapping = dict.fromkeys(range(2, 8), LONG)
    stops = [np.nan, np.nan, 5.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    signals = _signals_with_overrides(8, LONG, mapping, stops)
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    result = _run(frame, signals, risk=risk)
    trade = result.trades.iloc[0]
    assert trade["entry_ts"] == frame["ts"].iloc[3]
    # Target is 104 (4 ATR from entry 100 via RiskParams tp), stop is 95.
    assert trade["stop_price"] == pytest.approx(95.0)
    assert trade["target_price"] == pytest.approx(104.0)


def test_nan_override_falls_back_to_risk_params() -> None:
    frame = atr_bars([100.0] * 8)
    mapping = dict.fromkeys(range(2, 8), LONG)
    signals = _signals_with_overrides(8, LONG, mapping, [np.nan] * 8)
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    result = _run(frame, signals, risk=risk)
    assert result.trades.iloc[0]["stop_price"] == pytest.approx(98.0)


def test_degenerate_atr_refuses_entry() -> None:
    """A flat market whose ATR decays to float noise (~1e-4 on price 100)
    must not open a position: dividing any move by a ~1e-4 risk_per_unit
    manufactures absurd R-multiples (observed live on early BTC 4H bars,
    where expectancy printed at -594R). The guard refuses entries whose
    ATR is below 1e-4 of the fill price (0.01% -- still far below any real
    bar; the observed degenerate decay runs from ~5e-8 up to ~2e-6 of price,
    all refused, while genuine bars sit orders of magnitude above)."""
    prices = [100.0] * 30
    frame = atr_bars(prices, range_width=1e-7)
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    result = _run(frame, _hold(30, LONG), risk=risk)
    assert result.trades.empty
    # Control: a sane ATR on the same prices trades normally.
    sane = _run(
        atr_bars(prices, range_width=1.0),
        _hold(30, LONG),
        risk=risk,
    )
    assert not sane.trades.empty


def test_candidate_key_distinguishes_exit_rules() -> None:
    from bot.strategies.base import Candidate
    from bot.strategies.ema_cross import EmaCross

    fixed = Candidate(EmaCross(), RiskParams.fixed())
    trail = Candidate(EmaCross(), RiskParams.trailing())
    be = Candidate(EmaCross(), RiskParams.breakeven_trailing())
    keys = {fixed.key, trail.key, be.key}
    assert len(keys) == 3
