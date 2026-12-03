"""Market-regime labelling.

Used by Phase 3 to report whether an edge survives in more than one regime, and
by Phase 4 to refuse alerts when the current regime is one where the strategy
historically fails.

Labels are causal: the label at bar t uses bars <= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.features.indicators import atr, sma

BULL = "bull"
BEAR = "bear"
SIDEWAYS = "sideways"
REGIMES = (BULL, BEAR, SIDEWAYS)


def label_regimes(
    df: pd.DataFrame,
    *,
    trend_n: int = 200,
    slope_n: int = 20,
    vol_n: int = 100,
    high_vol_quantile: float = 0.8,
) -> pd.Series:
    """Label each bar as bull / bear / sideways.

    Trend is price relative to a long SMA plus the direction of that SMA; a
    market that is above a rising average is bull, below a falling one is bear,
    and everything else (including the warm-up period) is sideways.
    """
    close = df["close"].astype("float64")
    trend = sma(close, trend_n)
    rising = trend.diff(slope_n) > 0
    above = close > trend

    labels = np.full(len(df), SIDEWAYS, dtype=object)
    labels[(above & rising).to_numpy()] = BULL
    labels[(~above & ~rising).to_numpy()] = BEAR
    return pd.Series(labels, index=df.index, name="regime")


def volatility_regime(
    df: pd.DataFrame, *, atr_n: int = 14, vol_n: int = 100, high_vol_quantile: float = 0.8
) -> pd.Series:
    """Flag bars whose normalised ATR sits in the top quantile of recent history."""
    close = df["close"].astype("float64")
    atr_pct = atr(df["high"], df["low"], close, atr_n) / close
    threshold = atr_pct.rolling(vol_n, min_periods=vol_n).quantile(high_vol_quantile)
    return (atr_pct > threshold).fillna(False).rename("high_vol")


def regime_frame(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    return pd.DataFrame({"regime": label_regimes(df, **kwargs), "high_vol": volatility_regime(df)})
