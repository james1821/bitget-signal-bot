"""Tests for the five additional strategy families.

They are held to the same standard as the originals: causal, both directions,
valid position values, and non-empty grids. Nothing here asserts that a strategy
is profitable, because that is a property of the data, not the code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.features.advanced import (
    adx,
    keltner,
    macd,
    rolling_range,
    supertrend,
    volume_ratio,
    zscore,
)
from bot.strategies import STRATEGIES, get_strategy
from bot.strategies.base import FLAT, LONG, SHORT
from bot.strategies.luxalgo import LUX_STRATEGIES
from conftest import make_frame

NEW = ["supertrend", "adx_trend", "keltner", "zscore_reversion", "macd_momentum"]


def _frame(n: int = 500, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    closes = 100 + 10 * np.sin(t / 25.0) + np.cumsum(rng.normal(0, 0.45, n))
    closes = np.maximum(closes, 1.0)
    return make_frame(
        list(closes), highs=[c * 1.005 for c in closes], lows=[c * 0.995 for c in closes]
    )


# ---------------------------------------------------------------- indicators


def test_supertrend_direction_flips_over_time() -> None:
    """0 marks the warm-up bars before ATR exists; the strategy maps it to flat."""
    frame = _frame(400)
    _line, trend = supertrend(frame["high"], frame["low"], frame["close"], period=10)
    values = set(trend.dropna().unique().tolist())
    assert values <= {-1, 0, 1}
    # A trending-then-reversing series should produce both real directions.
    assert 1 in values and -1 in values
    # The zeros must only be the leading warm-up, never scattered through the series.
    zero_idx = trend[trend == 0].index
    assert len(zero_idx) == 0 or int(zero_idx.max()) < 20


def test_supertrend_is_causal() -> None:
    frame = _frame(400)
    full = supertrend(frame["high"], frame["low"], frame["close"], period=10)[1]
    prefix = supertrend(
        frame["high"].iloc[:250], frame["low"].iloc[:250], frame["close"].iloc[:250], period=10
    )[1]
    pd.testing.assert_series_equal(
        full.iloc[:250].reset_index(drop=True), prefix.reset_index(drop=True)
    )


def test_adx_is_bounded_and_positive() -> None:
    frame = _frame(400)
    adx_values, plus_di, minus_di = adx(frame["high"], frame["low"], frame["close"], period=14)
    clean = adx_values.dropna()
    assert (clean >= 0).all() and (clean <= 100).all()
    assert (plus_di.dropna() >= 0).all()
    assert (minus_di.dropna() >= 0).all()


def test_adx_is_causal() -> None:
    frame = _frame(400)
    full = adx(frame["high"], frame["low"], frame["close"], period=14)[0]
    prefix = adx(
        frame["high"].iloc[:220], frame["low"].iloc[:220], frame["close"].iloc[:220], period=14
    )[0]
    pd.testing.assert_series_equal(
        full.iloc[:220].reset_index(drop=True), prefix.reset_index(drop=True)
    )


def test_keltner_bands_wrap_the_centre_in_volatile_data() -> None:
    frame = _frame(300)
    centre, upper, lower = keltner(frame["high"], frame["low"], frame["close"], period=20)
    valid = centre.notna() & upper.notna() & lower.notna()
    assert (upper[valid] >= centre[valid]).all()
    assert (lower[valid] <= centre[valid]).all()


def test_keltner_is_causal() -> None:
    frame = _frame(400)
    full = keltner(frame["high"], frame["low"], frame["close"], period=20)[1]
    prefix = keltner(
        frame["high"].iloc[:200], frame["low"].iloc[:200], frame["close"].iloc[:200], period=20
    )[1]
    pd.testing.assert_series_equal(
        full.iloc[:200].reset_index(drop=True), prefix.reset_index(drop=True)
    )


def test_zscore_is_standardised() -> None:
    frame = _frame(400)
    values = zscore(frame["close"], 40).dropna()
    # A rolling z-score should sit in a plausible range, centred near zero.
    assert abs(values.mean()) < 0.5
    assert values.abs().max() < 10


def test_zscore_is_causal() -> None:
    frame = _frame(400)
    full = zscore(frame["close"], 40)
    prefix = zscore(frame["close"].iloc[:200], 40)
    pd.testing.assert_series_equal(
        full.iloc[:200].reset_index(drop=True), prefix.reset_index(drop=True)
    )


def test_macd_histogram_is_line_minus_signal() -> None:
    frame = _frame(300)
    line, signal_line, hist = macd(frame["close"], fast=12, slow=26)
    both = line.notna() & signal_line.notna()
    np.testing.assert_allclose(hist[both].to_numpy(), (line[both] - signal_line[both]).to_numpy())


def test_macd_is_causal() -> None:
    frame = _frame(400)
    full = macd(frame["close"], fast=12, slow=26)[0]
    prefix = macd(frame["close"].iloc[:220], fast=12, slow=26)[0]
    pd.testing.assert_series_equal(
        full.iloc[:220].reset_index(drop=True), prefix.reset_index(drop=True)
    )


def test_rolling_range_excludes_the_current_bar() -> None:
    """Bar t must not be compared against a range containing its own extremes."""
    high = pd.Series([1.0, 2.0, 3.0, 100.0])
    low = pd.Series([0.5, 0.6, 0.7, 0.8])
    values = rolling_range(high, low, 3)
    assert values.iloc[3] == pytest.approx(3.0 - 0.5)


def test_volume_ratio_centres_around_one() -> None:
    volume = pd.Series([100.0] * 40 + [200.0])
    ratio = volume_ratio(volume, 20).dropna()
    assert ratio.iloc[-1] == pytest.approx(2.0, rel=0.05)


# ---------------------------------------------------------------- strategies


def test_all_new_strategies_are_registered() -> None:
    for name in NEW:
        assert name in STRATEGIES


def test_total_strategy_count() -> None:
    assert len(STRATEGIES) == 14 + len(LUX_STRATEGIES)


@pytest.mark.parametrize("name", NEW)
def test_new_strategy_emits_only_valid_positions(name: str) -> None:
    signals = get_strategy(name)().generate_signals(_frame())
    assert set(np.unique(signals.position.to_numpy())) <= {LONG, SHORT, FLAT}


@pytest.mark.parametrize("name", NEW)
def test_new_strategy_is_causal(name: str) -> None:
    cls = get_strategy(name)
    frame = _frame(600)
    full = cls().generate_signals(frame).position
    prefix = cls().generate_signals(frame.iloc[:400].copy()).position
    pd.testing.assert_series_equal(
        full.iloc[:400].reset_index(drop=True), prefix.reset_index(drop=True)
    )


@pytest.mark.parametrize("name", NEW)
def test_new_strategy_takes_both_directions(name: str) -> None:
    cls = get_strategy(name)
    found_long = found_short = False
    for seed in range(10):
        signals = cls().generate_signals(_frame(600, seed=seed)).position
        found_long = found_long or bool((signals == LONG).any())
        found_short = found_short or bool((signals == SHORT).any())
        if found_long and found_short:
            break
    assert found_long, f"{name} never went long"
    assert found_short, f"{name} never went short"


@pytest.mark.parametrize("name", NEW)
def test_new_strategy_has_a_non_empty_grid(name: str) -> None:
    grid = get_strategy(name).grid()
    assert grid
    keys = {tuple(sorted(g.items())) for g in grid}
    assert len(keys) == len(grid)


def test_keltner_covers_both_modes() -> None:
    modes = {int(g["mode"]) for g in get_strategy("keltner").grid()}
    assert modes == {0, 1}


def test_adx_higher_threshold_trades_less() -> None:
    """A stricter ADX gate must reduce trade count, not increase it."""
    cls = get_strategy("adx_trend")
    frame = _frame(700)
    loose = (cls(adx_n=14, threshold=20).generate_signals(frame).position != FLAT).sum()
    strict = (cls(adx_n=14, threshold=30).generate_signals(frame).position != FLAT).sum()
    assert strict <= loose


def test_macd_rejects_fast_greater_than_slow() -> None:
    strategy = get_strategy("macd_momentum")(fast=26, slow=12)
    assert (strategy.generate_signals(_frame()).position == FLAT).all()
