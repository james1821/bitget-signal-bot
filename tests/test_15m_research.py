"""Tests for the 15_min_trade research controls (cost gate, exits, execution, regime).

All fixtures use ``atr_n=1`` so ATR is exactly 1.0 and every level is exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.strategies.base import FLAT, LONG, SHORT, RiskParams, Signals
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
