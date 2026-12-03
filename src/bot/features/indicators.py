"""Indicator and regime features.

Every function here is strictly causal: the value at bar ``t`` is computed from
bars ``<= t`` only. Breakout channels in particular exclude the current bar,
otherwise a bar would be tested against a channel containing its own high.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n, min_periods=n).mean()


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(
        axis=1
    )


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's ATR (exponential smoothing with alpha = 1/n)."""
    return true_range(high, low, close).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()

    # A run of pure gains gives avg_loss == 0; RSI is 100 there, not NaN.
    out = pd.Series(np.nan, index=close.index, dtype="float64")
    normal = avg_loss > 0
    rs = avg_gain[normal] / avg_loss[normal]
    out[normal] = 100.0 - 100.0 / (1.0 + rs)
    out[~normal & avg_gain.notna() & (avg_gain > 0)] = 100.0
    out[~normal & avg_gain.notna() & (avg_gain == 0)] = 50.0
    return out


def bollinger(
    close: pd.Series, n: int = 20, k: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return (mid, upper, lower, width). Width is normalised by the mid band."""
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper = mid + k * sd
    lower = mid - k * sd
    width = (upper - lower) / mid
    return mid, upper, lower, width


def donchian(high: pd.Series, low: pd.Series, n: int = 20) -> tuple[pd.Series, pd.Series]:
    """Prior-n-bar channel, deliberately shifted so bar t cannot test itself."""
    upper = high.rolling(n, min_periods=n).max().shift(1)
    lower = low.rolling(n, min_periods=n).min().shift(1)
    return upper, lower


def rolling_percentile(series: pd.Series, n: int) -> pd.Series:
    """Percentile rank of the current value within the trailing n values (0..1)."""
    return series.rolling(n, min_periods=n).apply(
        lambda window: float(np.mean(window[:-1] <= window[-1])), raw=True
    )


def realised_volatility(close: pd.Series, n: int = 20) -> pd.Series:
    return close.pct_change().rolling(n, min_periods=n).std(ddof=0)
