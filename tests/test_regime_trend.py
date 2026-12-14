"""Tests for the regime-gated trend strategy (Phase C).

Properties:
* registered and reachable through get_strategy;
* causal (prefix recompute is identical);
* never long in a bear regime, never short in a bull regime, never positioned
  in the sideways/warm-up bars;
* takes both directions on trending data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.features.regimes import BEAR, BULL, label_regimes
from bot.strategies import STRATEGIES, get_strategy
from bot.strategies.base import FLAT, LONG, SHORT
from bot.strategies.luxalgo import LUX_STRATEGIES
from conftest import make_frame


def _frame(n: int = 900, seed: int = 11) -> pd.DataFrame:
    """A series with a long uptrend, a downtrend and chop in between."""
    rng = np.random.default_rng(seed)
    parts = [
        np.cumsum(rng.normal(0.35, 0.5, n // 3)) + 100.0,
        np.cumsum(rng.normal(0.0, 0.5, n // 3)),
        np.cumsum(rng.normal(-0.35, 0.5, n - 2 * (n // 3))),
    ]
    closes = np.concatenate(
        [parts[0], parts[0][-1] + parts[1], parts[0][-1] + parts[1][-1] + parts[2]]
    )
    closes = np.maximum(closes, 1.0)
    return make_frame(
        list(closes), highs=[c * 1.005 for c in closes], lows=[c * 0.995 for c in closes]
    )


def test_regime_trend_is_registered() -> None:
    assert "regime_trend" in STRATEGIES
    assert len(STRATEGIES) == 11 + len(LUX_STRATEGIES)


def test_regime_trend_is_causal() -> None:
    cls = get_strategy("regime_trend")
    frame = _frame(900)
    full = cls().generate_signals(frame).position
    prefix = cls().generate_signals(frame.iloc[:600].copy()).position
    pd.testing.assert_series_equal(
        full.iloc[:600].reset_index(drop=True), prefix.reset_index(drop=True)
    )


def test_regime_trend_only_trades_with_the_regime() -> None:
    cls = get_strategy("regime_trend")
    frame = _frame(1200)
    signals = cls().generate_signals(frame).position
    regimes = label_regimes(frame, trend_n=200, slope_n=20)
    # Long only where bull, short only where bear, flat elsewhere.
    assert ((signals == LONG) <= (regimes == BULL)).all()
    assert ((signals == SHORT) <= (regimes == BEAR)).all()
    assert set(signals[regimes == "sideways"].unique()) <= {FLAT}


def test_regime_trend_takes_both_directions() -> None:
    cls = get_strategy("regime_trend")
    frame = _frame(1500)
    signals = cls().generate_signals(frame).position
    assert (signals == LONG).any()
    assert (signals == SHORT).any()


def test_regime_trend_rejects_fast_ge_slow() -> None:
    cls = get_strategy("regime_trend")
    strategy = cls(fast=34, slow=12)
    assert (strategy.generate_signals(_frame(400)).position == FLAT).all()
