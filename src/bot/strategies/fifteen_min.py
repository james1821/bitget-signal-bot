"""15 Min Trade: EMA-cloud pullback with BX Trender confirmation.

Rules (as specified by the user):

LONG
1. EMA 21 > EMA 89 > EMA 200 (bullish cloud).
2. Price pulls back to/touches EMA 89 (low <= EMA 89 within the pullback window).
3. BX Trender issues a bullish signal (T3 momentum shift up).
4. BX Trender trend line is green (rising) and above zero.
5. Confirmation candle closes above EMA 200.

SHORT
1. EMA 200 > EMA 89 > EMA 21 (bearish cloud).
2. Price pulls back to/touches EMA 89 (high >= EMA 89 within the pullback window).
3. BX Trender issues a bearish signal.
4. BX Trender trend line is red (falling) and below zero.
5. Confirmation candle closes below EMA 21.

Exits
-----
The reference strategy has no fixed take-profit: a long exits on the next
opposing bearish BX signal, a short on the next opposing bullish BX signal.
The engine fills the resulting flat signal at the next bar's open (reason
``signal``). An ATR/swing based emergency stop and a maximum holding period are
separate risk controls supplied through ``RiskParams``; they are not part of
the reference exit rule.

The BX Trender calculation is the clearly labelled ``BX Trender Approximation``
from ``bot.features.bxtrender`` (public open-source reconstruction, not a
verified bar-for-bar copy of the original Pine script).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bot.features.advanced import adx
from bot.features.bxtrender import (
    IMPLEMENTATION_LABEL,
    PROVENANCE_NOTE,
    BXTrenderConfig,
    BXTrenderResult,
    bx_trender,
)
from bot.features.indicators import atr, ema
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy

EMA_FAST = 21
EMA_MID = 89
EMA_SLOW = 200


@dataclass(slots=True)
class FifteenMinIndicators:
    ema_fast: pd.Series
    ema_mid: pd.Series
    ema_slow: pd.Series
    bx: BXTrenderResult
    bull_align: pd.Series
    bear_align: pd.Series
    touch_long: pd.Series
    touch_short: pd.Series


def compute_indicators(df: pd.DataFrame) -> FifteenMinIndicators:
    """Causal EMA cloud + BX Trender approximation for a frame."""
    close = df["close"].astype("float64")
    fast = ema(close, EMA_FAST)
    mid = ema(close, EMA_MID)
    slow = ema(close, EMA_SLOW)
    bx = bx_trender(close, config=BXTrenderConfig())
    bull_align = ((fast > mid) & (mid > slow)).fillna(False)
    bear_align = ((slow > mid) & (mid > fast)).fillna(False)
    touch_long = (df["low"].astype("float64") <= mid).fillna(False)
    touch_short = (df["high"].astype("float64") >= mid).fillna(False)
    return FifteenMinIndicators(
        ema_fast=fast,
        ema_mid=mid,
        ema_slow=slow,
        bx=bx,
        bull_align=bull_align,
        bear_align=bear_align,
        touch_long=touch_long,
        touch_short=touch_short,
    )


def attach_htf_bias(
    frame: pd.DataFrame,
    htf_frame: pd.DataFrame,
    *,
    htf_interval_ms: int,
    exec_interval_ms: int = 15 * 60 * 1000,
    ema_bars: int = 20,
    slope_bars: int = 3,
    adx_n: int = 14,
    prefix: str = "htf",
) -> pd.DataFrame:
    """Attach causal higher-timeframe bias columns to an execution frame.

    Only HTF bars that have *closed* by the execution bar's close are joined,
    so a 15m decision at bar i's close can use the HTF bar finishing at or
    before that same instant. The output columns are ``htf_long_ok``,
    ``htf_short_ok``, ``htf_adx`` and ``htf_bias``.
    """
    out = frame.copy()
    htf = htf_frame.sort_values("ts").reset_index(drop=True)
    close = htf["close"].astype("float64")
    htf_ema = ema(close, int(ema_bars))
    slope = htf_ema.diff(int(slope_bars))
    htf_adx, _, _ = adx(
        htf["high"].astype("float64"),
        htf["low"].astype("float64"),
        close,
        period=int(adx_n),
    )
    right = pd.DataFrame(
        {
            "htf_close_ts": htf["ts"].astype("int64") + int(htf_interval_ms),
            "htf_long_ok": ((slope > 0) & htf_ema.notna()).fillna(False).to_numpy(dtype=bool),
            "htf_short_ok": ((slope < 0) & htf_ema.notna()).fillna(False).to_numpy(dtype=bool),
            "htf_adx": htf_adx.to_numpy(dtype="float64"),
        }
    )
    left = pd.DataFrame(
        {"__pos": np.arange(len(out)), "exec_close_ts": out["ts"].astype("int64") + int(exec_interval_ms)}
    )
    merged = pd.merge_asof(
        left.sort_values("exec_close_ts"),
        right.sort_values("htf_close_ts"),
        left_on="exec_close_ts",
        right_on="htf_close_ts",
        direction="backward",
        allow_exact_matches=True,
    ).sort_values("__pos")
    long_ok = merged["htf_long_ok"].fillna(False).to_numpy(dtype=bool)
    short_ok = merged["htf_short_ok"].fillna(False).to_numpy(dtype=bool)
    out[f"{prefix}_long_ok"] = long_ok
    out[f"{prefix}_short_ok"] = short_ok
    out[f"{prefix}_adx"] = merged["htf_adx"].to_numpy(dtype="float64")
    out[f"{prefix}_bias"] = np.where(long_ok, "bull", np.where(short_ok, "bear", "sideways"))
    return out


def regime_filters(
    df: pd.DataFrame, risk: RiskParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal entry filters: (htf_long_ok, htf_short_ok, vol_ok).

    With ``htf_use_columns`` the directional bias comes from precomputed causal
    higher-timeframe columns (see :func:`attach_htf_bias`). Otherwise it is an
    EMA on the execution timeframe whose slope is measured over
    ``htf_slope_bars``; both series use only bars <= t. The volatility filter
    requires ATR/close >= ``min_vol_pct``.
    """
    n = len(df)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty, empty
    close = df["close"].astype("float64")
    if risk.htf_use_columns:
        prefix = risk.htf_prefix
        long_col, short_col = f"{prefix}_long_ok", f"{prefix}_short_ok"
        if long_col not in df.columns or short_col not in df.columns:
            raise ValueError(
                f"htf_use_columns requires {long_col} and {short_col} columns"
            )
        htf_long = df[long_col].fillna(False).to_numpy(dtype=bool)
        htf_short = df[short_col].fillna(False).to_numpy(dtype=bool)
    elif int(risk.htf_ema_bars) > 0:
        htf_ema = ema(close, int(risk.htf_ema_bars))
        slope = htf_ema.diff(int(risk.htf_slope_bars))
        valid = htf_ema.notna()
        htf_long = ((slope > 0) & valid).fillna(False).to_numpy(dtype=bool)
        htf_short = ((slope < 0) & valid).fillna(False).to_numpy(dtype=bool)
    else:
        htf_long = np.ones(n, dtype=bool)
        htf_short = np.ones(n, dtype=bool)
    if float(risk.min_vol_pct) > 0:
        atr_values = atr(df["high"], df["low"], df["close"], risk.atr_n)
        atr_pct = atr_values / close
        vol_ok = (atr_pct >= float(risk.min_vol_pct)).fillna(False).to_numpy(dtype=bool)
    else:
        vol_ok = np.ones(n, dtype=bool)
    if float(risk.min_adx) > 0:
        adx_values, _, _ = adx(
            df["high"].astype("float64"),
            df["low"].astype("float64"),
            close,
            period=int(risk.adx_n),
        )
        chop_ok = (
            (adx_values >= float(risk.min_adx)).fillna(False).to_numpy(dtype=bool)
        )
        vol_ok = vol_ok & chop_ok
    if risk.htf_use_columns and float(risk.min_htf_adx) > 0:
        adx_col = f"{risk.htf_prefix}_adx"
        if adx_col not in df.columns:
            raise ValueError(f"min_htf_adx requires the {adx_col} column")
        htf_chop_ok = (
            (df[adx_col].astype("float64") >= float(risk.min_htf_adx))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        vol_ok = vol_ok & htf_chop_ok
    return htf_long, htf_short, vol_ok


class FifteenMinTrade(Strategy):
    name = "15_min_trade"
    display_name = "15 Min Trade"
    description = (
        "15-minute EMA 21/89/200 cloud pullback confirmed by BX Trender; exits on "
        "opposing BX signal with separate emergency stop and max-holding controls. "
        "Uses the clearly labelled BX Trender Approximation."
    )
    indicator_label = IMPLEMENTATION_LABEL
    default_risk_pct = 0.02
    prefers_intraday = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("pullback_window", (4, 8, 12)),
            ParamSpec("swing_lookback", (5, 10, 20)),
        )

    @classmethod
    def default_risk(cls) -> RiskParams:
        return RiskParams(
            atr_n=14,
            stop_atr=2.0,
            take_profit_atr=0.0,  # original strategy has no fixed take-profit
            max_holding_bars=192,
            max_daily_loss_r=3.0,
        )

    @classmethod
    def methodology(cls) -> dict[str, str]:
        return {
            "indicator": IMPLEMENTATION_LABEL,
            "provenance": PROVENANCE_NOTE,
            "ema_fast": str(EMA_FAST),
            "ema_mid": str(EMA_MID),
            "ema_slow": str(EMA_SLOW),
        }

    def _stop_multiple(
        self,
        *,
        side: int,
        index: int,
        close: float,
        low: np.ndarray,
        high: np.ndarray,
        atr_values: np.ndarray,
        risk: RiskParams,
    ) -> float:
        """Emergency stop distance as an ATR multiple, based on prior swing.

        The engine reads this override from the signal bar and applies it to the
        next bar's open, so the actual stop distance (entry - stop) equals the
        swing distance measured on the confirmation bar. If the swing is invalid
        or too tight relative to ATR, fall back to the configured ATR multiple.
        """
        lookback = int(self.params["swing_lookback"])
        atr_now = float(atr_values[index]) if index < len(atr_values) else float("nan")
        if not np.isfinite(atr_now) or atr_now <= 0:
            return float(risk.stop_atr)
        start = max(0, index - lookback)
        if index <= start:
            return float(risk.stop_atr)
        if side == LONG:
            swing = float(low[start:index].min())
            distance = close - swing
        else:
            swing = float(high[start:index].max())
            distance = swing - close
        if not np.isfinite(distance) or distance <= 0.25 * atr_now:
            return float(risk.stop_atr)
        return float(distance / atr_now)

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        resolved = risk or RiskParams()
        pullback_window = int(self.params["pullback_window"])
        ind = compute_indicators(df)

        close = df["close"].to_numpy(dtype="float64")
        low = df["low"].to_numpy(dtype="float64")
        high = df["high"].to_numpy(dtype="float64")
        fast = ind.ema_fast.to_numpy(dtype="float64")
        slow = ind.ema_slow.to_numpy(dtype="float64")
        bull_align = ind.bull_align.to_numpy(dtype=bool)
        bear_align = ind.bear_align.to_numpy(dtype=bool)
        touch_long = ind.touch_long.to_numpy(dtype=bool)
        touch_short = ind.touch_short.to_numpy(dtype=bool)
        bull_signal = ind.bx.bull_signal.to_numpy(dtype=bool)
        bear_signal = ind.bx.bear_signal.to_numpy(dtype=bool)
        trend_green = ind.bx.trend_green.to_numpy(dtype=bool)
        trend_red = ind.bx.trend_red.to_numpy(dtype=bool)
        atr_values = atr(df["high"], df["low"], df["close"], resolved.atr_n).to_numpy(
            dtype="float64"
        )
        htf_long_ok, htf_short_ok, vol_ok = regime_filters(df, resolved)
        n = len(df)
        mid = ind.ema_mid.to_numpy(dtype="float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            trend_sep = np.abs(fast - slow) / atr_values
            long_depth = (mid - low) / atr_values
            short_depth = (high - mid) / atr_values
            bar_range = (high - low) / atr_values
            if "volume" in df.columns:
                volume = df["volume"].astype("float64")
                vol_mean = volume.rolling(20, min_periods=5).mean()
                volume_ratio = (volume / vol_mean).fillna(1.0).to_numpy(dtype="float64")
            else:
                volume_ratio = np.ones(n, dtype="float64")
        trend_sep = np.nan_to_num(trend_sep, nan=0.0, posinf=0.0, neginf=0.0)
        bar_range = np.nan_to_num(bar_range, nan=0.0, posinf=0.0, neginf=0.0)
        long_depth = np.nan_to_num(long_depth, nan=0.0, posinf=0.0, neginf=0.0)
        short_depth = np.nan_to_num(short_depth, nan=0.0, posinf=0.0, neginf=0.0)

        position = np.zeros(n, dtype="int8")
        stop_mult = np.full(n, np.nan, dtype="float64")
        score = np.full(n, np.nan, dtype="float64")
        pos = FLAT
        long_active = False
        short_active = False
        long_last = -10**9
        short_last = -10**9

        for i in range(n):
            # Pullback arming, only while the cloud alignment holds on this bar.
            if bull_align[i]:
                if touch_long[i]:
                    long_active = True
                    long_last = i
                elif long_active and (i - long_last) >= pullback_window:
                    long_active = False
            else:
                long_active = False
            if bear_align[i]:
                if touch_short[i]:
                    short_active = True
                    short_last = i
                elif short_active and (i - short_last) >= pullback_window:
                    short_active = False
            else:
                short_active = False

            if pos == LONG:
                if bear_signal[i]:
                    pos = FLAT
                    position[i] = FLAT
                    long_active = False
                else:
                    position[i] = LONG
                continue
            if pos == SHORT:
                if bull_signal[i]:
                    pos = FLAT
                    position[i] = FLAT
                    short_active = False
                else:
                    position[i] = SHORT
                continue

            long_ok = (
                bull_align[i]
                and long_active
                and bull_signal[i]
                and trend_green[i]
                and np.isfinite(slow[i])
                and close[i] > slow[i]
                and htf_long_ok[i]
                and vol_ok[i]
            )
            short_ok = (
                bear_align[i]
                and short_active
                and bear_signal[i]
                and trend_red[i]
                and np.isfinite(fast[i])
                and close[i] < fast[i]
                and htf_short_ok[i]
                and vol_ok[i]
            )
            if long_ok:
                pos = LONG
                position[i] = LONG
                long_active = False
                stop_mult[i] = self._stop_multiple(
                    side=LONG,
                    index=i,
                    close=float(close[i]),
                    low=low,
                    high=high,
                    atr_values=atr_values,
                    risk=resolved,
                )
                score[i] = (
                    long_depth[i] + trend_sep[i] + bar_range[i] + volume_ratio[i]
                )
            elif short_ok:
                pos = SHORT
                position[i] = SHORT
                short_active = False
                stop_mult[i] = self._stop_multiple(
                    side=SHORT,
                    index=i,
                    close=float(close[i]),
                    low=low,
                    high=high,
                    atr_values=atr_values,
                    risk=resolved,
                )
                score[i] = (
                    short_depth[i] + trend_sep[i] + bar_range[i] + volume_ratio[i]
                )

        return Signals(
            pd.Series(position, index=df.index, dtype="int8"),
            stop_atr=pd.Series(stop_mult, index=df.index, dtype="float64"),
            limit_price=pd.Series(ind.ema_mid.to_numpy(), index=df.index, dtype="float64"),
            score=pd.Series(score, index=df.index, dtype="float64"),
        )
