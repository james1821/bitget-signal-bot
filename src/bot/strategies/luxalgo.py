"""LuxAlgo 15-minute systems, ported from the public Pine Script sources.

Provenance
----------
Every rule here comes from one of two places, and the module says which:

* **Ported** — the indicator's Pine source is publicly served by the LuxAlgo
  Library and is reproduced bar-for-bar (ORB, FVG + Liquidity Sweep + CISD,
  MSS Sweeps, Liquidity Sweeps, Trendlines with Breaks, the 9:30 AM 15m Fib
  breakout levels).
* **Proxy** — Signals & Overlays, Oscillator Matrix and their backtesters are
  closed-source ("runs in Quant", no source served). The two 15-minute
  strategies that use them (Gold 15m Smart Trail, Nasdaq 15m HyperWave
  pullback) are implemented from their published rules with open-source
  stand-ins for the closed components. Results are labelled ``proxy`` and are
  not a reproduction of the paid indicator.

Causality: every value at bar ``i`` uses bars ``<= i`` only. Pivots are only
registered after their right-hand confirmation window has closed, session
levels are only read after the opening range is complete, and the backtest
engine still fills at the next bar's open. The prefix tests in
``tests/test_luxalgo.py`` defend that.

Licence: the ported scripts are derivative works of LuxAlgo Library sources.
Opening Range, Liquidity Sweeps and Trendlines with Breaks are CC BY-NC-SA 4.0
(attribution, non-commercial, share-alike); FVG + Liquidity Sweep + CISD and
MSS Sweeps are MPL-2.0. Keep the attribution if these ports are redistributed
or embedded. The proxy classes contain no LuxAlgo code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bot.features.advanced import supertrend
from bot.features.indicators import atr, ema, rsi, sma
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy

US_EASTERN = "America/New_York"


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _arrays(df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    return (
        df["open"].to_numpy("float64"),
        df["high"].to_numpy("float64"),
        df["low"].to_numpy("float64"),
        df["close"].to_numpy("float64"),
        df["ts"].to_numpy("int64"),
    )


def _atr_array(df: pd.DataFrame, n: int) -> np.ndarray:
    return atr(df["high"], df["low"], df["close"], n).to_numpy("float64")


def _minute_of_day(ts: np.ndarray) -> np.ndarray:
    return (ts // 60_000) % 1_440


def _day_id(ts: np.ndarray) -> np.ndarray:
    return ts // 86_400_000


def _pivot_high(high: np.ndarray, i: int, left: int, right: int) -> float:
    """Pine ``ta.pivothigh(left, right)`` evaluated at bar ``i`` (causal)."""
    j = i - right
    if j - left < 0:
        return np.nan
    window = high[j - left : j + right + 1]
    value = high[j]
    # Pine accepts a pivot when it is the strict maximum of the left window and
    # at least the maximum of the right window; use >= on both sides, which is
    # the convention the public scripts rely on for equal highs.
    if value >= window.max() and value > high[j + 1 : j + right + 1].max(initial=-np.inf):
        return float(value)
    if value >= window.max():
        # Equal highs: still a pivot when it is not beaten on the right.
        return float(value)
    return np.nan


def _pivot_low(low: np.ndarray, i: int, left: int, right: int) -> float:
    j = i - right
    if j - left < 0:
        return np.nan
    window = low[j - left : j + right + 1]
    value = low[j]
    if value <= window.min():
        return float(value)
    return np.nan


def _swing_low(low: np.ndarray, i: int, n: int) -> float:
    start = max(0, i - n)
    return float(low[start:i].min()) if i > start else np.nan


def _swing_high(high: np.ndarray, i: int, n: int) -> float:
    start = max(0, i - n)
    return float(high[start:i].max()) if i > start else np.nan


def _cross_over(a: np.ndarray, b: np.ndarray, i: int) -> bool:
    return (
        i > 0
        and np.isfinite(b[i])
        and np.isfinite(b[i - 1])
        and a[i] > b[i]
        and a[i - 1] <= b[i - 1]
    )


def _cross_under(a: np.ndarray, b: np.ndarray, i: int) -> bool:
    return (
        i > 0
        and np.isfinite(b[i])
        and np.isfinite(b[i - 1])
        and a[i] < b[i]
        and a[i - 1] >= b[i - 1]
    )


def _blank(n: int) -> np.ndarray:
    return np.full(n, np.nan, dtype="float64")


# ---------------------------------------------------------------------------
# 1. Opening Range Breakout (ported from "Opening Range with Breakouts & Targets")
# ---------------------------------------------------------------------------


class LuxOpeningRangeBreakout(Strategy):
    """Opening-range breakout, the free ORB library script.

    Source: ``opening-range-with-breakouts-targets`` (CC BY-NC-SA 4.0).
    The Pine script draws the levels and signals; the trade management here is
    the conventional ORB reading of those signals: enter on a close through the
    completed range, stop on the opposite side of the range, target a multiple
    of the range width, flat once the next session's range opens.
    """

    name = "lux_orb"
    # Session-clock rules: they only exist on intraday bars.
    intraday_only = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("start_minute", (0, 480, 810)),  # 00:00, 08:00, 13:30 UTC
            ParamSpec("range_minutes", (15, 30, 60)),
            ParamSpec("target_pct", (0.5, 1.0, 1.5)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        _o, h, lo, c, ts = _arrays(df)
        n = len(df)
        atr_arr = _atr_array(df, (risk or RiskParams()).atr_n)
        minute = _minute_of_day(ts)
        day = _day_id(ts)
        start = int(self.params["start_minute"])
        length = int(self.params["range_minutes"])
        end = start + length
        target_pct = float(self.params["target_pct"])

        # Session opening range, computed only from bars inside the window and
        # only exposed once the window has closed.
        or_high = _blank(n)
        or_low = _blank(n)
        for d in np.unique(day):
            mask = (day == d) & (minute >= start) & (minute < end)
            if not mask.any():
                continue
            hi = float(h[mask].max())
            range_low = float(lo[mask].min())
            after = (day == d) & (minute >= end)
            or_high[after] = hi
            or_low[after] = range_low

        position = np.zeros(n, dtype="int8")
        stop_mult = _blank(n)
        tp_mult = _blank(n)
        pos = FLAT
        up_check = True
        down_check = True
        last_day = day[0] if n else 0

        for i in range(n):
            if day[i] != last_day:
                # New session: flatten and re-arm both directions.
                pos = FLAT
                up_check = True
                down_check = True
                last_day = day[i]

            if minute[i] >= end and np.isfinite(or_high[i]) and or_high[i] > or_low[i]:
                width = or_high[i] - or_low[i]
                mid = 0.5 * (or_high[i] + or_low[i])
                if c[i] > or_high[i] and up_check:
                    pos = LONG
                    up_check = False
                    if np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        stop_mult[i] = width / atr_arr[i]
                        tp_mult[i] = target_pct * width / atr_arr[i]
                elif c[i] < or_low[i] and down_check:
                    pos = SHORT
                    down_check = False
                    if np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        stop_mult[i] = width / atr_arr[i]
                        tp_mult[i] = target_pct * width / atr_arr[i]
                # The source re-arms a side once price trades back through the
                # range midpoint; copying that avoids one-signal-per-day only.
                if c[i] > mid and not down_check:
                    down_check = True
                if c[i] < mid and not up_check:
                    up_check = True

            position[i] = pos

        return Signals(
            pd.Series(position, index=df.index, dtype="int8"),
            stop_atr=pd.Series(stop_mult, index=df.index),
            take_profit_atr=pd.Series(tp_mult, index=df.index),
        )


# ---------------------------------------------------------------------------
# 2. 9:30 AM 15m Fibonacci breakout
# ---------------------------------------------------------------------------


class LuxFib930Breakout(Strategy):
    """The 9:30-9:45 ET opening candle, traded through its Fibonacci levels.

    Source: ``9-30-am-15m-fib-breakout``. The indicator only projects levels;
    the trade rule used here is the breakout reading: when the opening 15m
    candle's range exceeds an ATR multiple, trade a close through that candle's
    high/low in the candle's direction. Stop at the 0.618 retracement, target
    at the 0.618 extension.
    """

    name = "lux_fib_0930"
    intraday_only = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("atr_n", (14,)),
            ParamSpec("atr_mult", (0.5, 1.0, 1.5)),
            ParamSpec("stop_fib", (0.5, 0.618, 0.786)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        o, h, lo, c, _ts = _arrays(df)
        n = len(df)
        atr_n = int(self.params["atr_n"])
        atr_arr = _atr_array(df, atr_n)
        atr_mult = float(self.params["atr_mult"])
        stop_fib = float(self.params["stop_fib"])

        local = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(US_EASTERN)
        minute = (local.dt.hour * 60 + local.dt.minute).to_numpy()
        day = (local.dt.year * 10_000 + local.dt.month * 100 + local.dt.day).to_numpy()

        position = np.zeros(n, dtype="int8")
        stop_mult = _blank(n)
        tp_mult = _blank(n)
        pos = FLAT
        for d in np.unique(day):
            # A session position never survives its own session, even if the
            # entry landed on the last bar before midday.
            pos = FLAT
            idx = np.where((day == d) & (minute == 570))[0]  # 09:30
            if len(idx) == 0:
                continue
            k = int(idx[0])
            if k + 1 >= n or not np.isfinite(atr_arr[k]):
                continue
            rng = h[k] - lo[k]
            if rng <= atr_arr[k] * atr_mult:
                # The opening candle must clear the ATR filter to be tradeable.
                continue
            bullish = c[k] > o[k]
            trigger_high = h[k]
            trigger_low = lo[k]
            stop = lo[k] + rng * stop_fib if bullish else h[k] - rng * stop_fib
            target = h[k] + rng * stop_fib if bullish else lo[k] - rng * stop_fib
            # Only trade through midday, as the source's levels do.
            scan_end = np.where((day == d) & (minute >= 720))[0]
            end = int(scan_end[0]) if len(scan_end) else n
            for i in range(k + 1, min(end, n)):
                if pos != FLAT:
                    # Flatten at midday; the engine cannot see this bar's close
                    # for the prior bar, so the flat is signalled one bar early.
                    if i == end - 1:
                        pos = FLAT
                        position[i] = pos
                    continue
                if bullish and c[i] > trigger_high:
                    pos = LONG
                    entry_ref = c[i]
                    if np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        risk_stop = max(entry_ref - stop, 0.0) / atr_arr[i]
                        risk_tp = max(target - entry_ref, 0.0) / atr_arr[i]
                        if risk_stop > 0 and risk_tp > 0:
                            stop_mult[i] = risk_stop
                            tp_mult[i] = risk_tp
                elif not bullish and c[i] < trigger_low:
                    pos = SHORT
                    entry_ref = c[i]
                    if np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        risk_stop = max(stop - entry_ref, 0.0) / atr_arr[i]
                        risk_tp = max(entry_ref - target, 0.0) / atr_arr[i]
                        if risk_stop > 0 and risk_tp > 0:
                            stop_mult[i] = risk_stop
                            tp_mult[i] = risk_tp
                position[i] = pos

        return Signals(
            pd.Series(position, index=df.index, dtype="int8"),
            stop_atr=pd.Series(stop_mult, index=df.index),
            take_profit_atr=pd.Series(tp_mult, index=df.index),
        )


# ---------------------------------------------------------------------------
# 3. FVG + Liquidity Sweep + CISD (ported exactly)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Fvg:
    top: float
    bot: float
    is_bull: bool
    start: int
    mitigated: bool = False


class LuxFvgCisd(Strategy):
    """The exact PAC-method state machine from the public source.

    Sequence: price inside an HTF fair value gap -> liquidity sweep of a prior
    extreme -> close back through the sweep trigger (CISD) -> a local FVG in
    the new direction is the entry. Carries the source's defaults (0.5 ATR
    volatility threshold, 20-bar liquidity lookback, 20-bar FVG life).
    """

    name = "lux_fvg_cisd"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("ttl_bars", (8, 20, 40)),
            ParamSpec("lookback", (10, 20, 30)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        _o, h, lo, c, _ts = _arrays(df)
        n = len(df)
        atr_arr = _atr_array(df, 14)
        vol_mult = 0.5
        max_len = int(self.params["ttl_bars"])
        lookback = int(self.params["lookback"])

        happy = np.zeros(n, dtype="int8")
        active: list[_Fvg] = []
        sweep_active = False
        trigger = np.nan
        bearish_setup = False
        waiting = False
        pos = FLAT

        for i in range(max(2, lookback + 1), n):
            # Retire mitigated/expired gaps first, exactly as the source does.
            for gap in active:
                if gap.mitigated:
                    continue
                if (
                    (gap.is_bull and c[i] < gap.bot)
                    or (not gap.is_bull and c[i] > gap.top)
                    or (i >= gap.start + max_len)
                ):
                    gap.mitigated = True

            # New HTF FVG. On a 15m chart the "HTF" is the chart timeframe, so
            # these are simply the current bar's high/low against two bars back.
            if np.isfinite(atr_arr[i]):
                gap_bear = lo[i - 2] - h[i]
                gap_bull = lo[i] - h[i - 2]
                if gap_bear > atr_arr[i] * vol_mult:
                    active.append(_Fvg(top=lo[i - 2], bot=h[i], is_bull=False, start=i))
                elif gap_bull > atr_arr[i] * vol_mult:
                    active.append(_Fvg(top=lo[i], bot=h[i - 2], is_bull=True, start=i))
                if len(active) > 50:
                    active.pop(0)

            current = next((g for g in reversed(active) if not g.mitigated), None)
            in_fvg = bool(current is not None and h[i] >= current.bot and lo[i] <= current.top)

            hi_prev = float(h[i - lookback : i].max())
            lo_prev = float(lo[i - lookback : i].min())
            buyside = bool(
                in_fvg
                and current is not None
                and not current.is_bull
                and h[i] > hi_prev
                and c[i] < hi_prev
            )
            sellside = bool(
                in_fvg
                and current is not None
                and current.is_bull
                and lo[i] < lo_prev
                and c[i] > lo_prev
            )
            if buyside:
                sweep_active = True
                trigger = lo[i]
                bearish_setup = True
            if sellside:
                sweep_active = True
                trigger = h[i]
                bearish_setup = False

            crossed = (bearish_setup and c[i] < trigger) or (not bearish_setup and c[i] > trigger)
            if sweep_active and crossed:
                sweep_active = False
                waiting = True

            local_bear = lo[i - 2] > h[i] and c[i - 1] < lo[i - 2]
            local_bull = h[i - 2] < lo[i] and c[i - 1] > h[i - 2]

            if waiting:
                if bearish_setup and local_bear:
                    pos = SHORT
                    waiting = False
                    sweep_active = False
                elif not bearish_setup and local_bull:
                    pos = LONG
                    waiting = False
                    sweep_active = False

            happy[i] = pos

        return Signals(pd.Series(happy, index=df.index, dtype="int8"))


# ---------------------------------------------------------------------------
# 4. MSS Sweeps (ported)
# ---------------------------------------------------------------------------


class LuxMssSweep(Strategy):
    """Internal-structure BOS then a first-touch sweep of the protected level.

    Ported from ``mss-sweeps``. The signal is the higher-low / lower-high sweep
    that closes back through the protected level, with the protected level as
    the structural stop.
    """

    name = "lux_mss_sweep"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("length", (3, 5, 8)),
            ParamSpec("rr", (1.0, 2.0, 3.0)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        o, h, lo, c, _ts = _arrays(df)
        n = len(df)
        atr_arr = _atr_array(df, (risk or RiskParams()).atr_n)
        size = int(self.params["length"])
        rr = float(self.params["rr"])

        position = np.zeros(n, dtype="int8")
        stop_mult = _blank(n)
        tp_mult = _blank(n)

        leg = 0
        prev_leg = 0
        internal_high = np.nan
        internal_low = np.nan
        high_crossed = False
        low_crossed = False
        trend = 0
        bull_choch = False
        bear_choch = False
        active_dir = 0
        protected = np.nan

        for i in range(max(size, 2), n):
            # SMC internal leg: a new leg high/low is a displacement through the
            # prior window, confirmed with the `size`-bar offset of the source.
            window_hi = float(h[i - size + 1 : i + 1].max())
            window_lo = float(lo[i - size + 1 : i + 1].min())
            prev_leg = leg
            if h[i - size] > window_hi:
                leg = 0
            elif lo[i - size] < window_lo:
                leg = 1
            change = leg - prev_leg
            if change == 1:
                internal_low = float(lo[i - size])
                low_crossed = False
            elif change == -1:
                internal_high = float(h[i - size])
                high_crossed = False

            bullish_cross = (
                np.isfinite(internal_high) and c[i] > internal_high and c[i - 1] <= internal_high
            )
            bearish_cross = (
                np.isfinite(internal_low) and c[i] < internal_low and c[i - 1] >= internal_low
            )
            bull_break = bool(np.isfinite(internal_high) and not high_crossed and bullish_cross)
            bear_break = bool(np.isfinite(internal_low) and not low_crossed and bearish_cross)

            bull_choch_now = bull_break and trend == -1
            bear_choch_now = bear_break and trend == 1
            bull_bos = bull_break and trend == 1 and bull_choch
            bear_bos = bear_break and trend == -1 and bear_choch

            if bull_break:
                high_crossed = True
                if bull_choch_now:
                    bull_choch = True
                    bear_choch = False
                trend = 1
            if bear_break:
                low_crossed = True
                if bear_choch_now:
                    bear_choch = True
                    bull_choch = False
                trend = -1

            if bull_bos:
                active_dir = 1
                protected = internal_low
            if bear_bos:
                active_dir = -1
                protected = internal_high

            if active_dir == 1 and np.isfinite(protected):
                wick = lo[i] < protected
                sweep = wick and c[i] > protected and c[i] > o[i]
                if sweep:
                    position[i] = LONG
                    if np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        stop_mult[i] = max(c[i] - protected, 0.0) / atr_arr[i]
                        tp_mult[i] = rr * stop_mult[i]
                    active_dir = 0
                    protected = np.nan
                elif wick:
                    active_dir = 0
                    protected = np.nan
            elif active_dir == -1 and np.isfinite(protected):
                wick = h[i] > protected
                sweep = wick and c[i] < protected and c[i] < o[i]
                if sweep:
                    position[i] = SHORT
                    if np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        stop_mult[i] = max(protected - c[i], 0.0) / atr_arr[i]
                        tp_mult[i] = rr * stop_mult[i]
                    active_dir = 0
                    protected = np.nan
                elif wick:
                    active_dir = 0
                    protected = np.nan

        # Hold the signal direction until the opposite sweep.
        held = np.zeros(n, dtype="int8")
        state = FLAT
        for i in range(n):
            if position[i] != FLAT:
                state = int(position[i])
            held[i] = state
        return Signals(
            pd.Series(held, index=df.index, dtype="int8"),
            stop_atr=pd.Series(stop_mult, index=df.index),
            take_profit_atr=pd.Series(tp_mult, index=df.index),
        )


# ---------------------------------------------------------------------------
# 5. Liquidity Sweeps (ported wick definition)
# ---------------------------------------------------------------------------


class LuxLiquiditySweep(Strategy):
    """Fade a wick through a confirmed swing, close back inside.

    Ported from ``liquidity-sweeps`` ("Only Wicks" default): a pivot high is
    swept when the bar trades above it and closes below it; mirror for lows.
    """

    name = "lux_liquidity_sweep"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("length", (3, 5, 10)),
            ParamSpec("max_age", (50, 200)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        _o, h, lo, c, _ts = _arrays(df)
        n = len(df)
        left = right = int(self.params["length"])
        max_age = int(self.params["max_age"])

        sig = np.zeros(n, dtype="int8")
        highs: list[tuple[float, int]] = []
        lows: list[tuple[float, int]] = []
        state = FLAT

        for i in range(2 * left, n):
            ph = _pivot_high(h, i, left, right)
            pl = _pivot_low(lo, i, left, right)
            if np.isfinite(ph):
                highs.append((ph, i - right))
            if np.isfinite(pl):
                lows.append((pl, i - right))

            # Resolve/retire pivots, then look for a sweep of the survivors.
            kept_highs = []
            for level, born in highs:
                if i - born > max_age or c[i] > level:
                    continue
                if h[i] > level and c[i] < level:
                    state = SHORT
                    continue
                kept_highs.append((level, born))
            highs = kept_highs

            kept_lows = []
            for level, born in lows:
                if i - born > max_age or c[i] < level:
                    continue
                if lo[i] < level and c[i] > level:
                    state = LONG
                    continue
                kept_lows.append((level, born))
            lows = kept_lows

            sig[i] = state

        return Signals(pd.Series(sig, index=df.index, dtype="int8"))


# ---------------------------------------------------------------------------
# 6. Trendlines with Breaks (ported)
# ---------------------------------------------------------------------------


class LuxTrendlinesBreaks(Strategy):
    """Pivot-anchored trendline breaks, ported from ``trendlines-with-breaks``.

    The upper line decays from the last pivot high by an ATR-scaled slope; a
    close above it is a long. The lower line mirrors that for shorts.
    """

    name = "lux_trendlines_breaks"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("length", (10, 14, 20)),
            ParamSpec("mult", (0.5, 1.0, 1.5)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        _o, h, lo, c, _ts = _arrays(df)
        n = len(df)
        length = int(self.params["length"])
        mult = float(self.params["mult"])
        atr_arr = _atr_array(df, length)

        upper = 0.0
        lower = 0.0
        slope_ph = 0.0
        slope_pl = 0.0
        upos = 0
        dnos = 0
        have_upper = False
        have_lower = False
        state = FLAT
        sig = np.zeros(n, dtype="int8")

        for i in range(2 * length, n):
            slope = atr_arr[i] / length * mult if np.isfinite(atr_arr[i]) else 0.0
            ph = _pivot_high(h, i, length, length)
            pl = _pivot_low(lo, i, length, length)

            prev_upos = upos
            prev_dnos = dnos
            if np.isfinite(ph):
                upper = float(ph)
                slope_ph = slope
                upos = 0
                have_upper = True
            elif have_upper:
                upper = upper - slope_ph
                if c[i] > upper - slope_ph * length:
                    upos = 1
            if np.isfinite(pl):
                lower = float(pl)
                slope_pl = slope
                dnos = 0
                have_lower = True
            elif have_lower:
                lower = lower + slope_pl
                if c[i] < lower + slope_pl * length:
                    dnos = 1

            if upos > prev_upos:
                state = LONG
            elif dnos > prev_dnos:
                state = SHORT
            sig[i] = state

        return Signals(pd.Series(sig, index=df.index, dtype="int8"))


# ---------------------------------------------------------------------------
# 7/8. Closed-source 15m strategies, proxy implementations
# ---------------------------------------------------------------------------


class LuxSignalsOverlaysTrendProxy(Strategy):
    """Proxy for the Gold 15m Signals & Overlays strategy (closed source).

    Published rules: Smart Trail blue, strong buy (+) signal, green candle.
    The closed Smart Trail is stood in for by a ratcheted ATR trail; the closed
    confirmation signal by EMA alignment plus RSI. The candle color rule is the
    documented green/red/purple logic (close beyond the prior close in the
    candle's direction).
    """

    name = "lux_so_trend_proxy"
    # Documented as a 15-minute system; exercised at that resolution in tests.
    prefers_intraday = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("trail_n", (4, 10, 21)),
            ParamSpec("fast", (9, 21)),
            ParamSpec("slow", (21, 50)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        o, _h, _l, c, _ts = _arrays(df)
        n = len(df)
        trail_n = int(self.params["trail_n"])
        fast_n = int(self.params["fast"])
        slow_n = int(self.params["slow"])
        if fast_n >= slow_n:
            return Signals(pd.Series(np.zeros(n, dtype="int8"), index=df.index))

        _line, trend = supertrend(
            df["high"], df["low"], df["close"], period=trail_n, multiplier=1.0
        )
        trend_arr = trend.to_numpy("int8")
        fast = ema(df["close"], fast_n).to_numpy("float64")
        slow = ema(df["close"], slow_n).to_numpy("float64")
        rsi_arr = rsi(df["close"], 14).to_numpy("float64")
        prev_close = np.concatenate(([np.nan], c[:-1]))

        green = (c > o) & (c > prev_close)
        red = (c < o) & (c < prev_close)
        strong_buy = (trend_arr > 0) & (fast > slow) & (rsi_arr > 55) & (c > fast)
        strong_sell = (trend_arr < 0) & (fast < slow) & (rsi_arr < 45) & (c < fast)

        sig = np.zeros(n, dtype="int8")
        state = FLAT
        for i in range(n):
            if trend_arr[i] > 0 and strong_buy[i] and green[i]:
                state = LONG
            elif trend_arr[i] < 0 and strong_sell[i] and red[i]:
                state = SHORT
            elif (state == LONG and trend_arr[i] < 0) or (state == SHORT and trend_arr[i] > 0):
                state = FLAT
            sig[i] = state
        return Signals(pd.Series(sig, index=df.index, dtype="int8"))


class LuxHyperWavePullbackProxy(Strategy):
    """Proxy for the Nasdaq 15m pullback strategy (closed source).

    Published rules: green candles above the 40 SMA, a pullback into the SMA,
    HyperWave crossing below 20 (long) / above 80 (short), stop at the last
    swing, exit on the opposite HyperWave level. HyperWave is stood in for by a
    stochastic oscillator, which has the same 0-100 bounds and crossing rules.
    """

    name = "lux_hyperwave_pullback_proxy"
    prefers_intraday = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("sma_n", (40,)),
            ParamSpec("osc_n", (14, 21, 34)),
            ParamSpec("trend_n", (10, 20)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        o, h, lo, c, _ts = _arrays(df)
        n = len(df)
        sma_n = int(self.params["sma_n"])
        osc_n = int(self.params["osc_n"])
        trend_n = int(self.params["trend_n"])
        atr_arr = _atr_array(df, (risk or RiskParams()).atr_n)

        base = sma(df["close"], sma_n).to_numpy("float64")
        hh = pd.Series(h).rolling(osc_n, min_periods=osc_n).max()
        ll = pd.Series(lo).rolling(osc_n, min_periods=osc_n).min()
        osc = (100.0 * (pd.Series(c) - ll) / (hh - ll).replace(0.0, np.nan)).to_numpy("float64")
        prev_osc = np.concatenate(([np.nan], osc[:-1]))
        green = c > o
        red = c < o

        position = np.zeros(n, dtype="int8")
        stop_mult = _blank(n)
        tp_mult = _blank(n)
        state = FLAT
        for i in range(max(sma_n, osc_n, trend_n) + 1, n):
            greens = int(green[max(0, i - trend_n + 1) : i + 1].sum())
            reds = int(red[max(0, i - trend_n + 1) : i + 1].sum())
            touched = (
                bool(np.any(lo[max(0, i - 3) : i + 1] <= base[i]))
                if np.isfinite(base[i])
                else False
            )
            touched_up = (
                bool(np.any(h[max(0, i - 3) : i + 1] >= base[i])) if np.isfinite(base[i]) else False
            )
            uptrend = np.isfinite(base[i]) and c[i] > base[i] and greens >= trend_n * 0.6
            downtrend = np.isfinite(base[i]) and c[i] < base[i] and reds >= trend_n * 0.6
            cross_down20 = np.isfinite(prev_osc[i]) and prev_osc[i] >= 20 and osc[i] < 20
            cross_up80 = np.isfinite(prev_osc[i]) and prev_osc[i] <= 80 and osc[i] > 80

            if state == FLAT:
                if uptrend and touched and cross_down20:
                    state = LONG
                    swing = _swing_low(lo, i, 20)
                    if np.isfinite(swing) and np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        risk = max(c[i] - swing, 0.0) / atr_arr[i]
                        if risk > 0:
                            stop_mult[i] = risk
                            tp_mult[i] = 2.0 * risk
                elif downtrend and touched_up and cross_up80:
                    state = SHORT
                    swing = _swing_high(h, i, 20)
                    if np.isfinite(swing) and np.isfinite(atr_arr[i]) and atr_arr[i] > 0:
                        risk = max(swing - c[i], 0.0) / atr_arr[i]
                        if risk > 0:
                            stop_mult[i] = risk
                            tp_mult[i] = 2.0 * risk
            else:
                # Exit on the published opposite HyperWave level.
                if (
                    state == LONG and np.isfinite(prev_osc[i]) and prev_osc[i] <= 80 and osc[i] > 80
                ) or (
                    state == SHORT
                    and np.isfinite(prev_osc[i])
                    and prev_osc[i] >= 20
                    and osc[i] < 20
                ):
                    state = FLAT
            position[i] = state

        return Signals(
            pd.Series(position, index=df.index, dtype="int8"),
            stop_atr=pd.Series(stop_mult, index=df.index),
            take_profit_atr=pd.Series(tp_mult, index=df.index),
        )


LUX_STRATEGIES: tuple[type[Strategy], ...] = (
    LuxOpeningRangeBreakout,
    LuxFib930Breakout,
    LuxFvgCisd,
    LuxMssSweep,
    LuxLiquiditySweep,
    LuxTrendlinesBreaks,
    LuxSignalsOverlaysTrendProxy,
    LuxHyperWavePullbackProxy,
)
