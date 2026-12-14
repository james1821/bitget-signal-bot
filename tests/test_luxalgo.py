"""Contract tests for the LuxAlgo strategy ports.

The module under test distinguishes two provenances, and the tests do too:

* **Ported** scripts (ORB, the 9:30 fib levels, FVG + Liquidity Sweep + CISD,
  MSS Sweeps, Liquidity Sweeps, Trendlines with Breaks) are held to the same
  standard as every other strategy here: causal, valid positions, both
  directions reachable at the resolution they were written for.
* **Proxy** scripts (the closed-source Signals & Overlays and Oscillator Matrix
  systems) can only be checked for the same structural properties, never for
  fidelity to the paid indicator.

Nothing in this file asserts profitability. That is a property of the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.strategies import STRATEGIES, get_strategy
from bot.strategies.base import FLAT, LONG, SHORT
from bot.strategies.luxalgo import LUX_STRATEGIES, _pivot_high, _pivot_low
from conftest import make_frame
from test_strategies import _intraday_frame, _trendy_frame

US_EASTERN = "America/New_York"
JULY_2024_MS = 1_719_792_000_000  # 2024-07-01T00:00:00Z, inside US DST


def _et_minutes(frame: pd.DataFrame) -> np.ndarray:
    local = pd.to_datetime(frame["ts"], unit="ms", utc=True).dt.tz_convert(US_EASTERN)
    return (local.dt.hour * 60 + local.dt.minute).to_numpy()


def _summer_frame(n: int = 1500) -> pd.DataFrame:
    """15m bars starting in July, so 09:30 ET is 13:30 UTC rather than 14:30."""
    rng = np.random.default_rng(7)
    closes = 100 + np.cumsum(rng.normal(0.05, 1.0, n))
    closes = np.maximum(closes, 1.0)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return make_frame(
        list(closes),
        opens=list(opens),
        highs=list(closes + np.abs(rng.normal(0, 1.2, n))),
        lows=list(closes - np.abs(rng.normal(0, 1.2, n))),
        interval_ms=15 * 60_000,
        start_ms=JULY_2024_MS,
    )


def test_lux_strategies_are_registered() -> None:
    for cls in LUX_STRATEGIES:
        assert cls.name in STRATEGIES
        assert get_strategy(cls.name) is cls


@pytest.mark.parametrize("cls", LUX_STRATEGIES, ids=lambda c: c.name)
def test_grid_is_non_empty_and_deduplicated(cls: type) -> None:
    grid = cls.grid()
    assert grid
    keys = {tuple(sorted(g.items())) for g in grid}
    assert len(keys) == len(grid)


@pytest.mark.parametrize("cls", LUX_STRATEGIES, ids=lambda c: c.name)
def test_positions_are_only_plus_minus_one(cls: type) -> None:
    signals = cls().generate_signals(_intraday_frame(2000))
    values = np.unique(signals.position.to_numpy())
    assert set(values) <= {LONG, SHORT, FLAT}
    assert not signals.position.isna().any()


@pytest.mark.parametrize("cls", LUX_STRATEGIES, ids=lambda c: c.name)
def test_signals_are_causal(cls: type) -> None:
    """A prefix of the frame must produce a prefix of the signals."""
    frame = _intraday_frame(3000)
    full = cls().generate_signals(frame).position
    for cut in (1200, 2000, 2600):
        prefix = cls().generate_signals(frame.iloc[:cut].copy()).position
        pd.testing.assert_series_equal(
            full.iloc[:cut].reset_index(drop=True), prefix.reset_index(drop=True)
        )


@pytest.mark.parametrize("cls", LUX_STRATEGIES, ids=lambda c: c.name)
def test_both_directions_are_reachable(cls: type) -> None:
    found_long = found_short = False
    for seed in range(12):
        signals = cls().generate_signals(_intraday_frame(3000, seed=seed)).position
        found_long = found_long or bool((signals == LONG).any())
        found_short = found_short or bool((signals == SHORT).any())
        if found_long and found_short:
            break
    assert found_long, f"{cls.name} never went long"
    assert found_short, f"{cls.name} never went short"


def test_session_strategies_stay_flat_on_daily_bars() -> None:
    """The session-clock rules have no meaning without intraday bars."""
    for name in ("lux_orb", "lux_fib_0930"):
        signals = get_strategy(name)().generate_signals(_trendy_frame(500))
        assert (signals.position == FLAT).all(), name


def test_opening_range_entries_follow_the_completed_range() -> None:
    frame = _intraday_frame(3000)
    strategy = get_strategy("lux_orb")(start_minute=480, range_minutes=15, target_pct=1.0)
    signals = strategy.generate_signals(frame)
    entries = (signals.long_entries | signals.short_entries).to_numpy()
    # The ORB clock is UTC: crypto trades around the clock and the source's
    # session input defaults to the symbol's exchange time, which is UTC here.
    minutes = ((frame["ts"].to_numpy() // 60_000) % 1_440).astype(int)
    assert entries.any()
    assert (minutes[entries] >= 480 + 15).all()


def test_fib_breakout_entries_are_after_the_opening_candle() -> None:
    frame = _intraday_frame(3000)
    strategy = get_strategy("lux_fib_0930")(atr_n=14, atr_mult=0.5, stop_fib=0.618)
    signals = strategy.generate_signals(frame)
    entries = (signals.long_entries | signals.short_entries).to_numpy()
    minutes = _et_minutes(frame)
    assert entries.any()
    assert (minutes[entries] > 570).all()
    assert (minutes[entries] <= 720).all()


def test_fib_breakout_uses_new_york_time_across_dst() -> None:
    """In July, 09:30 ET is 13:30 UTC; a fixed UTC window would miss it."""
    frame = _summer_frame(1500)
    strategy = get_strategy("lux_fib_0930")(atr_n=14, atr_mult=0.5, stop_fib=0.618)
    signals = strategy.generate_signals(frame)
    entries = (signals.long_entries | signals.short_entries).to_numpy()
    utc_minutes = ((frame["ts"].to_numpy() // 60_000) % 1_440)[entries]
    assert entries.any()
    assert (utc_minutes >= 13 * 60 + 30).all()


def test_risk_overrides_are_never_zero_or_negative() -> None:
    the_class = get_strategy("lux_fib_0930")
    frame = _intraday_frame(3000)
    signals = the_class(atr_n=14, atr_mult=0.1, stop_fib=0.786).generate_signals(frame)
    for series in (signals.stop_atr, signals.take_profit_atr):
        assert series is not None
        present = series.dropna()
        assert (present > 0).all()


def test_pivot_helpers_are_causal() -> None:
    high = np.array([1.0, 2.0, 5.0, 4.0, 3.0])
    low = np.array([2.0, 1.0, -1.0, 0.0, 1.0])
    # A pivot at index 2 needs its two right-hand bars, so it cannot exist at
    # bar 3; it appears at bar 4 and never changes afterwards.
    assert np.isnan(_pivot_high(high, 3, 2, 2))
    assert _pivot_high(high, 4, 2, 2) == pytest.approx(5.0)
    assert np.isnan(_pivot_low(low, 3, 2, 2))
    assert _pivot_low(low, 4, 2, 2) == pytest.approx(-1.0)
