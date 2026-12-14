"""Strategy contract tests: signal types, both directions, and causality.

The most important test here is `test_*_signal_is_causal`: it confirms that
recomputing a strategy on truncated data produces identical signals for the
overlapping bars. Any strategy that reached forward would fail it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.strategies import STRATEGIES, all_candidates, get_strategy
from bot.strategies.base import FLAT, LONG, SHORT
from conftest import make_frame


def _trendy_frame(n: int = 400, seed: int = 11) -> pd.DataFrame:
    """A wandering series with tradable structure.

    Opens are the previous close and wicks are drawn at the scale of the
    bar-to-bar move, so candle bodies, true range and retracements are all
    realistic enough for structure-based strategies to fire. Earlier versions
    used flat opens and tiny wicks, which made every "green candle" condition
    false and starved the sweep/break rules of anything to sweep.
    """
    rng = np.random.default_rng(seed)
    drift = np.sin(np.linspace(0, 8, n)) * 3.0
    closes = 100 + np.cumsum(rng.normal(0.05, 1.0, n)) + drift
    closes = np.maximum(closes, 1.0)
    highs = closes + np.abs(rng.normal(0, 1.5, n))
    lows = closes - np.abs(rng.normal(0, 1.5, n))
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return make_frame(list(closes), opens=list(opens), highs=list(highs), lows=list(lows))


def test_the_original_five_strategies_are_registered() -> None:
    """The core set must always be present.

    Asserted as a subset rather than an exact set: pinning the total count makes
    every future addition fail this test for no good reason. The extended
    strategies have their own registration test.
    """
    assert {
        "ema_cross",
        "rsi_reversion",
        "donchian_breakout",
        "bollinger",
        "momentum_vol",
    } <= set(STRATEGIES)


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_signals_are_only_plus_minus_one(name: str) -> None:
    cls = get_strategy(name)
    strategy = cls()
    signals = strategy.generate_signals(_trendy_frame())
    assert set(np.unique(signals.position.to_numpy())) <= {LONG, SHORT, FLAT}


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_strategy_is_causal(name: str) -> None:
    """Signals for the first k bars must not change when later bars exist."""
    cls = get_strategy(name)
    frame = _trendy_frame(500)
    full = cls().generate_signals(frame).position

    for cut in (250, 350, 450):
        prefix = cls().generate_signals(frame.iloc[:cut].copy()).position
        pd.testing.assert_series_equal(
            full.iloc[:cut].reset_index(drop=True), prefix.reset_index(drop=True)
        )


def _intraday_frame(n: int = 3000, seed: int = 11) -> pd.DataFrame:
    """15-minute bars: session-clock strategies only exist on intraday data.

    Wicks are drawn at the same scale as the bar-to-bar move, so an intraday
    candle's range is comparable to its ATR -- as it is on real 15m data.
    """
    rng = np.random.default_rng(seed)
    drift = np.sin(np.linspace(0, 8, n)) * 3.0
    closes = 100 + np.cumsum(rng.normal(0.05, 1.0, n)) + drift
    closes = np.maximum(closes, 1.0)
    highs = closes + np.abs(rng.normal(0, 1.2, n))
    lows = closes - np.abs(rng.normal(0, 1.2, n))
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return make_frame(
        list(closes),
        opens=list(opens),
        highs=list(highs),
        lows=list(lows),
        interval_ms=15 * 60_000,
    )


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_strategy_takes_both_long_and_short(name: str) -> None:
    """Every strategy must be able to go both ways, per the spec."""
    cls = get_strategy(name)
    use_intraday = getattr(cls, "intraday_only", False) or getattr(cls, "prefers_intraday", False)
    frame_for = _intraday_frame if use_intraday else _trendy_frame
    n = 3000 if use_intraday else 500
    found_long = found_short = False
    for seed in range(12):
        signals = cls().generate_signals(frame_for(n, seed=seed)).position
        found_long = found_long or bool((signals == LONG).any())
        found_short = found_short or bool((signals == SHORT).any())
        if found_long and found_short:
            break
    assert found_long, f"{name} never generated a long"
    assert found_short, f"{name} never generated a short"


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_grid_is_non_empty_and_deduplicated(name: str) -> None:
    cls = get_strategy(name)
    grid = cls.grid()
    assert grid, f"{name} has an empty parameter grid"
    keys = {tuple(sorted(g.items())) for g in grid}
    assert len(keys) == len(grid)


def test_ema_rejects_fast_greater_than_slow() -> None:
    """A nonsense parameter combo must produce no trades, not garbage."""
    from bot.strategies.ema_cross import EmaCross

    strategy = EmaCross(fast=55, slow=21)
    signals = strategy.generate_signals(_trendy_frame())
    assert (signals.position == FLAT).all()


def test_unknown_parameter_raises() -> None:
    with pytest.raises(TypeError, match="unknown parameters"):
        get_strategy("ema_cross")(nonsense=1)


def test_candidate_key_is_stable_and_unique_per_param_set() -> None:
    candidates = all_candidates(["ema_cross"])
    keys = [c.key for c in candidates]
    assert len(keys) == len(set(keys))


def test_total_candidate_count_is_reportable() -> None:
    """Phase 3 needs this number for multiple-testing correction."""
    total = sum(get_strategy(n).grid_size() for n in STRATEGIES)
    assert total == len(all_candidates())


def test_validate_frame_rejects_missing_columns() -> None:
    frame = _trendy_frame().drop(columns=["high"])
    with pytest.raises(ValueError, match="missing columns"):
        get_strategy("ema_cross")().generate_signals(frame)


def test_validate_frame_rejects_non_range_index() -> None:
    frame = _trendy_frame().set_index("ts")
    with pytest.raises(ValueError, match="RangeIndex"):
        get_strategy("ema_cross")().generate_signals(frame)
