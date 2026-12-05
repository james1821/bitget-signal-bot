"""Additional indicators for the expanded strategy set.

Each is implemented from its published definition and kept strictly causal: the
value at bar t uses only bars <= t. The prefix-recompute tests in
``test_indicators.py`` cover these too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.features.indicators import atr, ema, sma


def supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series, *, period: int = 10, multiplier: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    """Supertrend line and trend direction (+1 up, -1 down).

    Standard formulation (Olivier Seban). The bands are ratcheted: once in an
    uptrend the lower band may only rise, which is what makes the line act as a
    trailing stop rather than flipping on every close.
    """
    atr_values = atr(high, low, close, period)
    hl2 = (high + low) / 2.0
    upper = (hl2 + multiplier * atr_values).to_numpy(dtype="float64")
    lower = (hl2 - multiplier * atr_values).to_numpy(dtype="float64")
    close_values = close.to_numpy(dtype="float64")
    n = len(close_values)

    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    trend = np.zeros(n, dtype="int8")

    for i in range(1, n):
        if not np.isfinite(upper[i]) or not np.isfinite(lower[i]):
            continue

        prev_upper = final_upper[i - 1]
        prev_lower = final_lower[i - 1]

        # Ratchet the bands, then flip direction when the close breaks through.
        if np.isfinite(prev_upper) and (upper[i] < prev_upper or close_values[i - 1] > prev_upper):
            final_upper[i] = upper[i]
        else:
            final_upper[i] = prev_upper if np.isfinite(prev_upper) else upper[i]

        if np.isfinite(prev_lower) and (lower[i] > prev_lower or close_values[i - 1] < prev_lower):
            final_lower[i] = lower[i]
        else:
            final_lower[i] = prev_lower if np.isfinite(prev_lower) else lower[i]

        if np.isfinite(prev_upper) and np.isfinite(prev_lower):
            if trend[i - 1] >= 0:
                trend[i] = -1 if close_values[i] < final_lower[i] else 1
            else:
                trend[i] = 1 if close_values[i] > final_upper[i] else -1
        else:
            trend[i] = 1 if close_values[i] > final_upper[i] else -1

    line = pd.Series(
        np.where(trend >= 0, final_lower, final_upper), index=close.index, dtype="float64"
    )
    return line, pd.Series(trend, index=close.index, dtype="int8")


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, *, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Average Directional Index with +DI and -DI (Wilder smoothing)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    alpha = 1.0 / period
    tr = pd.Series(
        np.maximum.reduce(
            [
                (high - low).to_numpy(dtype="float64"),
                (high - close.shift(1)).abs().to_numpy(dtype="float64"),
                (low - close.shift(1)).abs().to_numpy(dtype="float64"),
            ]
        ),
        index=close.index,
    )
    atr_s = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_s = (
        pd.Series(plus_dm, index=close.index)
        .ewm(alpha=alpha, adjust=False, min_periods=period)
        .mean()
    )
    minus_s = (
        pd.Series(minus_dm, index=close.index)
        .ewm(alpha=alpha, adjust=False, min_periods=period)
        .mean()
    )

    plus_di = 100.0 * plus_s / atr_s.replace(0.0, np.nan)
    minus_di = 100.0 * minus_s / atr_s.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_s = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return adx_s, plus_di, minus_di


def keltner(
    high: pd.Series, low: pd.Series, close: pd.Series, *, period: int = 20, multiplier: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Keltner channel: EMA centre with ATR-based bands.

    Differs from Bollinger by using ATR rather than standard deviation, so it
    reacts to range rather than to dispersion of closes.
    """
    centre = ema(close, period)
    atr_values = atr(high, low, close, period)
    upper = centre + multiplier * atr_values
    lower = centre - multiplier * atr_values
    return centre, upper, lower


def zscore(close: pd.Series, period: int = 20) -> pd.Series:
    """Rolling z-score of price against its own mean and standard deviation."""
    mean = sma(close, period)
    sd = close.rolling(period, min_periods=period).std(ddof=0)
    return (close - mean) / sd.replace(0.0, np.nan)


def macd(
    close: pd.Series, *, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line and histogram."""
    line = ema(close, fast) - ema(close, slow)
    signal_line = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, signal_line, line - signal_line


def rolling_range(high: pd.Series, low: pd.Series, period: int) -> pd.Series:
    """Highest high minus lowest low over the prior `period` bars, shifted.

    Shifted so bar t cannot compare itself against a range containing its own
    extremes, the same rule the Donchian channel follows.
    """
    return (
        high.rolling(period, min_periods=period).max()
        - low.rolling(period, min_periods=period).min()
    ).shift(1)


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume relative to its own trailing average."""
    average = volume.rolling(period, min_periods=period).mean()
    return volume / average.replace(0.0, np.nan)
