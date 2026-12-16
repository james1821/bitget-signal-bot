"""BX Trender approximation, kept separate and clearly labelled.

Provenance
----------
The original "B-Xtrender" was published by Bharat Jhunjhunwala in the IFTA
Journal and ported to TradingView by Puppytherapy. The public TradingView page
describes the indicator but does not expose the Pine source in the page text we
could retrieve, so the exact original signal filters and colour rules cannot be
verified line-for-line here.

The calculation below follows the public open-source reproduction published as
"B-Xtrender [Backtest Edition] @QuantTherapy" (Pine v4), which is also consistent
with the widely circulated TDX translation and Python port:

* short-term oscillator = RSI(EMA(close, 5) - EMA(close, 20), 15) - 50
* long-term trend line  = RSI(EMA(close, 20), 15) - 50
* signal line           = T3(short-term oscillator, length=5, b=0.7)
* bullish circle        = T3 turns up (current > previous, previous < prior)
* bearish circle        = T3 turns down
* green trend line      = trend line is above zero and rising
* red trend line        = trend line is below zero and falling

Because this is a reconstruction and not a verified bar-for-bar copy of the
original Pine script, it is labelled ``BX Trender Approximation`` everywhere and
must not be presented as reproducing TradingView results. Every series is
strictly causal: the value at bar ``t`` uses bars ``<= t`` only.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from bot.features.indicators import ema, rsi

IMPLEMENTATION_LABEL = "BX Trender Approximation"
PROVENANCE_NOTE = (
    "BX Trender Approximation: public open-source reconstruction (QuantTherapy "
    "B-Xtrender Backtest Edition / TDX port). The original Puppytherapy Pine "
    "source could not be verified line-for-line; this does not claim to reproduce "
    "TradingView results exactly."
)


@dataclass(frozen=True, slots=True)
class BXTrenderConfig:
    short_l1: int = 5
    short_l2: int = 20
    short_l3: int = 15
    long_l1: int = 20
    long_l2: int = 15
    t3_length: int = 5
    t3_b: float = 0.7


@dataclass(slots=True)
class BXTrenderResult:
    short_term: pd.Series
    trend: pd.Series
    signal: pd.Series
    bull_signal: pd.Series
    bear_signal: pd.Series
    trend_green: pd.Series
    trend_red: pd.Series
    label: str = IMPLEMENTATION_LABEL


def _t3(series: pd.Series, length: int = 5, b: float = 0.7) -> pd.Series:
    """Tillson T3: six nested EMAs combined with the standard coefficients."""
    e1 = ema(series, length)
    e2 = ema(e1, length)
    e3 = ema(e2, length)
    e4 = ema(e3, length)
    e5 = ema(e4, length)
    e6 = ema(e5, length)
    c1 = -b * b * b
    c2 = 3.0 * b * b + 3.0 * b * b * b
    c3 = -6.0 * b * b - 3.0 * b - 3.0 * b * b * b
    c4 = 1.0 + 3.0 * b + b * b * b + 3.0 * b * b
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def bx_trender(
    close: pd.Series,
    *,
    config: BXTrenderConfig | None = None,
) -> BXTrenderResult:
    """Compute the causal BX Trender approximation on a close series."""
    cfg = config or BXTrenderConfig()
    close = close.astype("float64")

    short_input = ema(close, cfg.short_l1) - ema(close, cfg.short_l2)
    short_term = rsi(short_input, cfg.short_l3) - 50.0
    trend = rsi(ema(close, cfg.long_l1), cfg.long_l2) - 50.0
    signal = _t3(short_term, cfg.t3_length, cfg.t3_b)

    prev1 = signal.shift(1)
    prev2 = signal.shift(2)
    bull_signal = ((signal > prev1) & (prev1 < prev2)).fillna(False).astype(bool)
    bear_signal = ((signal < prev1) & (prev1 > prev2)).fillna(False).astype(bool)

    trend_prev = trend.shift(1)
    trend_green = ((trend > 0.0) & (trend > trend_prev)).fillna(False).astype(bool)
    trend_red = ((trend < 0.0) & (trend < trend_prev)).fillna(False).astype(bool)

    return BXTrenderResult(
        short_term=short_term,
        trend=trend,
        signal=signal,
        bull_signal=bull_signal,
        bear_signal=bear_signal,
        trend_green=trend_green,
        trend_red=trend_red,
    )
