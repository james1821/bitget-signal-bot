"""Indicator correctness and, more importantly, indicator *causality*.

A look-ahead bug in an indicator is the classic way a backtest looks brilliant
and then fails live. The prefix test below asserts that the value at bar t is
identical whether computed on the full series or only on bars <= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.features.indicators import (
    atr,
    bollinger,
    donchian,
    ema,
    realised_volatility,
    rolling_percentile,
    rsi,
    sma,
    true_range,
)
from bot.features.regimes import BEAR, BULL, SIDEWAYS, label_regimes, volatility_regime
from conftest import make_frame


def _price_frame(n: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = 100 + np.cumsum(rng.normal(0, 1.0, n))
    highs = closes + np.abs(rng.normal(0, 0.5, n))
    lows = closes - np.abs(rng.normal(0, 0.5, n))
    return make_frame(list(closes), highs=list(highs), lows=list(lows))


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("sma", lambda d: sma(d["close"], 10)),
        ("ema", lambda d: ema(d["close"], 10)),
        ("rsi", lambda d: rsi(d["close"], 14)),
        ("atr", lambda d: atr(d["high"], d["low"], d["close"], 14)),
        ("bb_mid", lambda d: bollinger(d["close"], 20, 2.0)[0]),
        ("bb_width", lambda d: bollinger(d["close"], 20, 2.0)[3]),
        ("vol", lambda d: realised_volatility(d["close"], 20)),
    ],
)
def test_indicator_is_causal(name: str, fn) -> None:
    """Value at bar t must not change when future bars are appended."""
    frame = _price_frame(220)
    full = fn(frame)

    for cut in (120, 160, 200):
        prefix = fn(frame.iloc[:cut].copy())
        a = full.iloc[:cut].to_numpy(dtype="float64")
        b = prefix.to_numpy(dtype="float64")
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True)
        assert bool(np.all(both_nan | close)), f"{name} leaked future data at cut={cut}"


def test_true_range_matches_manual_calculation() -> None:
    high = pd.Series([10.0, 12.0, 11.0])
    low = pd.Series([9.0, 10.0, 8.0])
    close = pd.Series([9.5, 11.0, 9.0])
    tr = true_range(high, low, close)
    # Bar 0 has no previous close, so TR is just high - low.
    assert tr.iloc[0] == pytest.approx(1.0)
    # Bar 1: max(2.0, |12-9.5|, |10-9.5|) = 2.5
    assert tr.iloc[1] == pytest.approx(2.5)
    # Bar 2: max(3.0, |11-11|, |8-11|) = 3.0
    assert tr.iloc[2] == pytest.approx(3.0)


def test_rsi_is_100_on_a_pure_uptrend() -> None:
    closes = pd.Series(np.arange(1, 60, dtype="float64"))
    values = rsi(closes, 14)
    assert values.dropna().iloc[-1] == pytest.approx(100.0)


def test_rsi_is_0_on_a_pure_downtrend() -> None:
    closes = pd.Series(np.arange(100, 41, -1, dtype="float64"))
    values = rsi(closes, 14)
    assert values.dropna().iloc[-1] == pytest.approx(0.0)


def test_rsi_stays_within_bounds() -> None:
    values = rsi(_price_frame(300)["close"], 14).dropna()
    assert values.between(0.0, 100.0).all()


def test_donchian_excludes_the_current_bar() -> None:
    """Bar t must not be tested against a channel containing its own high."""
    high = pd.Series([1.0, 2.0, 3.0, 100.0])
    low = pd.Series([0.5, 0.6, 0.7, 0.8])
    upper, _lower = donchian(high, low, 3)
    # At the final bar the channel covers bars 0..2, so the 100 spike is excluded.
    assert upper.iloc[3] == pytest.approx(3.0)


def test_bollinger_width_is_zero_on_a_flat_series() -> None:
    _mid, upper, lower, width = bollinger(pd.Series([100.0] * 40), 20, 2.0)
    assert width.dropna().iloc[-1] == pytest.approx(0.0)
    assert upper.dropna().iloc[-1] == pytest.approx(lower.dropna().iloc[-1])


def test_rolling_percentile_bounds() -> None:
    series = pd.Series(np.linspace(1, 100, 150))
    pct = rolling_percentile(series, 50).dropna()
    assert pct.between(0.0, 1.0).all()


def test_regime_labels_are_the_expected_set() -> None:
    frame = _price_frame(300)
    labels = label_regimes(frame, trend_n=50, slope_n=5, vol_n=20)
    assert set(labels.unique()).issubset({BULL, BEAR, SIDEWAYS})


def test_regime_is_causal() -> None:
    frame = _price_frame(300)
    full = label_regimes(frame, trend_n=50, slope_n=5, vol_n=20)
    prefix = label_regimes(frame.iloc[:200].copy(), trend_n=50, slope_n=5, vol_n=20)
    assert full.iloc[:200].tolist() == prefix.tolist()


def test_strong_uptrend_is_labelled_bull() -> None:
    closes = list(np.linspace(100, 300, 400))
    frame = make_frame(closes)
    labels = label_regimes(frame, trend_n=100, slope_n=10, vol_n=50)
    assert labels.iloc[-1] == BULL


def test_strong_downtrend_is_labelled_bear() -> None:
    closes = list(np.linspace(300, 100, 400))
    frame = make_frame(closes)
    labels = label_regimes(frame, trend_n=100, slope_n=10, vol_n=50)
    assert labels.iloc[-1] == BEAR


def test_volatility_regime_is_boolean() -> None:
    frame = _price_frame(300)
    flags = volatility_regime(frame, atr_n=14, vol_n=50)
    assert flags.dtype == bool
