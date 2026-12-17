"""Dynamic support/resistance strategy on 15m BTCUSDT (Claudes_SupandRes).

Ported from the standalone ``sr_dynamic.py`` rules:

* No fixed SL/TP. Entries, stops and targets are derived from S/R zones built
  from causal pivots (15m, 1h, 4h) and previous day/week highs and lows.
* ENTRY: rejection/liquidity sweep of a strong zone, or retest of a freshly
  flipped zone.
* STOP: beyond the far edge of the traded zone (or the sweep wick) plus an ATR
  buffer.
* TARGET: near edge of the next strong opposing zone, re-targeted every bar as
  zones appear or break.
* TRAIL: once +``trail_after_r`` is reached, the stop ratchets behind newly
  confirmed strong same-side zones.
* A trade is skipped unless reward/risk to the next zone >= ``min_rr`` and the
  estimated cost is <= ``max_cost_r`` R.

Causality: pivots are usable only after their confirmation bars close, HTF
levels only after the HTF bar closes, the signal is evaluated on the closed bar
and the entry is filled on the following bar (or via a resting limit order).
The engine applies the per-bar dynamic stop/target arrays from the previous
bar's close only.

Defaults were tightened after trade analysis and dev walk-forward validation
(min_strength=6, min_rr=1.75, max_rr=3.0, trail_breakeven=1). The original
sr_dynamic.py behaviour is reproducible by passing min_strength=3, min_rr=1.5,
max_rr=0, trail_breakeven=0.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy

DUR_MS = {
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1D": 86_400_000,
    "1W": 604_800_000,
}
RULE = {"1h": "1h", "4h": "4h", "1D": "1D", "1W": "W-MON"}
DUR_TD = {
    "1h": pd.Timedelta("1h"),
    "4h": pd.Timedelta("4h"),
    "1D": pd.Timedelta("1D"),
    "1W": pd.Timedelta("7D"),
}


@dataclass(frozen=True, slots=True)
class _Params:
    piv_left: int = 5
    piv_right: int = 5
    htf_pivots: tuple = (("1h", 3, 3, 2.0), ("4h", 3, 3, 3.0))
    calendar: tuple = (("1D", 2.5), ("1W", 3.5))
    atr_n: int = 14
    tol_atr: float = 0.6
    pad_atr: float = 0.15
    halflife: int = 800
    max_zone_age: int = 4000
    max_dist_pct: float = 0.15
    setups: tuple = ("reject", "retest")
    min_strength: float = 3.0
    max_strength: float = 0.0
    wick_frac: float = 0.45
    touch_buf_atr: float = 0.10
    retest_window: int = 24
    break_buf_atr: float = 0.25
    trend: str = "with"
    sl_buf_atr: float = 0.35
    tp_min_strength: float = 3.0
    tp_buf_atr: float = 0.10
    min_rr: float = 1.5
    max_rr: float = 0.0
    max_risk_atr: float = 4.0
    max_cost_r: float = 0.15
    retarget_targets: bool = True
    trail: bool = True
    trail_after_r: float = 1.0
    trail_min_strength: float = 2.0
    trail_buf_atr: float = 0.35
    trail_breakeven: bool = False
    trail_lock_r: float = 0.0
    max_bars: int = 192
    entry_mode: str = "limit"
    limit_timeout: int = 2
    fee_maker: float = 0.0002
    fee_taker: float = 0.0006
    slip_atr: float = 0.05
    funding_8h: float = 0.0001
    cooldown: int = 8
    max_trades_day: int = 4


_DEFAULTS: dict[str, Any] = {
    "piv_left": 5,
    "piv_right": 5,
    "htf_pivots": "1h:3:3:2.0,4h:3:3:3.0",
    "calendar": "1D:2.5,1W:3.5",
    "atr_n": 14,
    "tol_atr": 0.6,
    "pad_atr": 0.15,
    "halflife": 800,
    "max_zone_age": 4000,
    "max_dist_pct": 0.15,
    "setups": "reject,retest",
    "min_strength": 6.0,
    "max_strength": 0.0,
    "wick_frac": 0.45,
    "touch_buf_atr": 0.10,
    "retest_window": 24,
    "break_buf_atr": 0.25,
    "trend": "with",
    "sl_buf_atr": 0.35,
    "tp_min_strength": 3.0,
    "tp_buf_atr": 0.10,
    "min_rr": 1.75,
    "max_rr": 3.0,
    "max_risk_atr": 4.0,
    "max_cost_r": 0.15,
    "retarget_targets": 1,
    "trail": 1,
    "trail_after_r": 1.0,
    "trail_min_strength": 2.0,
    "trail_buf_atr": 0.35,
    "trail_breakeven": 1,
    "trail_lock_r": 0.0,
    "max_bars": 192,
    "entry_mode": "limit",
    "limit_timeout": 2,
    "fee_maker": 0.0002,
    "fee_taker": 0.0006,
    "slip_atr": 0.05,
    "funding_8h": 0.0001,
    "cooldown": 8,
    "max_trades_day": 4,
}


def _parse_htf_pivots(value: Any) -> tuple:
    if isinstance(value, (tuple, list)):
        out = []
        for item in value:
            tf, left, right, weight = item
            out.append((str(tf), int(left), int(right), float(weight)))
        return tuple(out)
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        tf, left, right, weight = (piece.strip() for piece in part.split(":"))
        out.append((tf, int(left), int(right), float(weight)))
    return tuple(out)


def _parse_calendar(value: Any) -> tuple:
    if isinstance(value, (tuple, list)):
        return tuple((str(tf), float(weight)) for tf, weight in value)
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        tf, weight = (piece.strip() for piece in part.split(":"))
        out.append((tf, float(weight)))
    return tuple(out)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def _resolve_params(params: dict[str, Any]) -> _Params:
    p = dict(_DEFAULTS)
    p.update(params)
    return _Params(
        piv_left=int(p["piv_left"]),
        piv_right=int(p["piv_right"]),
        htf_pivots=_parse_htf_pivots(p["htf_pivots"]),
        calendar=_parse_calendar(p["calendar"]),
        atr_n=int(p["atr_n"]),
        tol_atr=float(p["tol_atr"]),
        pad_atr=float(p["pad_atr"]),
        halflife=max(int(p["halflife"]), 1),
        max_zone_age=int(p["max_zone_age"]),
        max_dist_pct=float(p["max_dist_pct"]),
        setups=tuple(
            piece.strip()
            for piece in (
                p["setups"].split(",") if isinstance(p["setups"], str) else p["setups"]
            )
            if str(piece).strip()
        ),
        min_strength=float(p["min_strength"]),
        max_strength=float(p["max_strength"]),
        wick_frac=float(p["wick_frac"]),
        touch_buf_atr=float(p["touch_buf_atr"]),
        retest_window=int(p["retest_window"]),
        break_buf_atr=float(p["break_buf_atr"]),
        trend=str(p["trend"]).strip().lower(),
        sl_buf_atr=float(p["sl_buf_atr"]),
        tp_min_strength=float(p["tp_min_strength"]),
        tp_buf_atr=float(p["tp_buf_atr"]),
        min_rr=float(p["min_rr"]),
        max_rr=float(p["max_rr"]),
        max_risk_atr=float(p["max_risk_atr"]),
        max_cost_r=float(p["max_cost_r"]),
        retarget_targets=_parse_bool(p["retarget_targets"]),
        trail=_parse_bool(p["trail"]),
        trail_after_r=float(p["trail_after_r"]),
        trail_min_strength=float(p["trail_min_strength"]),
        trail_buf_atr=float(p["trail_buf_atr"]),
        trail_breakeven=_parse_bool(p["trail_breakeven"]),
        trail_lock_r=float(p["trail_lock_r"]),
        max_bars=int(p["max_bars"]),
        entry_mode=str(p["entry_mode"]).strip().lower(),
        limit_timeout=int(p["limit_timeout"]),
        fee_maker=float(p["fee_maker"]),
        fee_taker=float(p["fee_taker"]),
        slip_atr=float(p["slip_atr"]),
        funding_8h=float(p["funding_8h"]),
        cooldown=int(p["cooldown"]),
        max_trades_day=int(p["max_trades_day"]),
    )


def _atr_series(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n).mean()


def _resample(dt_df: pd.DataFrame, tf: str, last_close: pd.Timestamp) -> pd.DataFrame:
    r = dt_df.resample(RULE[tf], closed="left", label="left")
    out = pd.DataFrame(
        {
            "open": r["open"].first(),
            "high": r["high"].max(),
            "low": r["low"].min(),
            "close": r["close"].last(),
        }
    ).dropna()
    if len(out):
        # Only complete buckets are usable: an HTF bar becomes known after it
        # closes, and a partial trailing bucket must not influence pivots.
        out = out[out.index + DUR_TD[tf] <= last_close]
    return out


def _find_pivots(highs: np.ndarray, lows: np.ndarray, left: int, right: int) -> list[tuple[int, float]]:
    n = len(highs)
    out: list[tuple[int, float]] = []
    if left <= 0 or right <= 0:
        return out
    for i in range(left, n - right):
        if highs[i] > highs[i - left : i].max() and highs[i] >= highs[i + 1 : i + right + 1].max():
            out.append((i, float(highs[i])))
        if lows[i] < lows[i - left : i].min() and lows[i] <= lows[i + 1 : i + right + 1].min():
            out.append((i, float(lows[i])))
    return out


def _build_events(
    dt_df: pd.DataFrame,
    ts_ms: np.ndarray,
    step_ms: int,
    p: _Params,
) -> dict[int, list[tuple[float, float]]]:
    n = len(dt_df)
    ev: dict[int, list[tuple[float, float]]] = defaultdict(list)
    last_close = dt_df.index[-1] + pd.Timedelta(milliseconds=step_ms)

    def avail(t: pd.Timestamp) -> int | None:
        t_ms = int(t.value // 1_000_000)
        k = int(np.searchsorted(ts_ms, t_ms - step_ms, side="left"))
        return k if k < n else None

    highs = dt_df["high"].to_numpy(dtype="float64")
    lows = dt_df["low"].to_numpy(dtype="float64")
    for i, px in _find_pivots(highs, lows, p.piv_left, p.piv_right):
        idx = i + p.piv_right
        if idx < n:
            ev[idx].append((px, 1.0))

    for tf, left, right, weight in p.htf_pivots:
        h = _resample(dt_df, tf, last_close)
        if h.empty:
            continue
        hh = h["high"].to_numpy(dtype="float64")
        ll = h["low"].to_numpy(dtype="float64")
        for j, px in _find_pivots(hh, ll, left, right):
            if j + right >= len(h):
                continue
            k = avail(h.index[j + right] + DUR_TD[tf])
            if k is not None:
                ev[k].append((px, weight))

    for tf, weight in p.calendar:
        h = _resample(dt_df, tf, last_close)
        if h.empty:
            continue
        hh = h["high"].to_numpy(dtype="float64")
        ll = h["low"].to_numpy(dtype="float64")
        for j in range(len(h)):
            k = avail(h.index[j] + DUR_TD[tf])
            if k is not None:
                ev[k].append((float(hh[j]), weight))
                ev[k].append((float(ll[j]), weight))
    return ev


def _trend_bias(dt_index: pd.DatetimeIndex, close: pd.Series) -> np.ndarray:
    h1 = close.resample("1h", closed="left", label="left").last().dropna()
    if h1.empty:
        return np.zeros(len(close), dtype="int8")
    ema50 = h1.ewm(span=50, adjust=False).mean()
    ema200 = h1.ewm(span=200, adjust=False).mean()
    b = np.sign(ema50 - ema200).shift(1)
    aligned = b.reindex(dt_index, method="ffill").fillna(0.0)
    return np.sign(aligned.to_numpy(dtype="float64")).astype("int8")


class _Zone:
    __slots__ = ("lo", "hi", "base", "touches", "last", "side", "brk", "brk_i", "brk_dir")

    def __init__(self, px: float, weight: float, i: int) -> None:
        self.lo = self.hi = px
        self.base = weight
        self.touches = 0
        self.last = i
        self.side = 0
        self.brk = 0
        self.brk_i = -10**9
        self.brk_dir = 0


def _add_level(
    zones: list[_Zone],
    px: float,
    weight: float,
    i: int,
    a: float,
    p: _Params,
) -> None:
    tol = p.tol_atr * a
    for z in zones:
        if (
            z.lo - tol <= px <= z.hi + tol
            and max(z.hi, px) - min(z.lo, px) <= 2.0 * tol
        ):
            z.lo = min(z.lo, px)
            z.hi = max(z.hi, px)
            z.base += weight
            z.last = i
            return
    zones.append(_Zone(px, weight, i))


def _bias_label(bias: int) -> str:
    if bias > 0:
        return "bull"
    if bias < 0:
        return "bear"
    return "neutral"


class ClaudesSupandRes(Strategy):
    name = "Claudes_SupandRes"
    display_name = "Claudes_SupandRes"
    description = (
        "Dynamic S/R strategy on 15m BTCUSDT perpetuals: rejection/retest "
        "entries at strong zones, structural stops, next-zone targets "
        "re-targeted every bar, and S/R ratchet trailing after +1R."
    )
    indicator_label = "Dynamic S/R"
    prefers_intraday = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return tuple(ParamSpec(name, (value,)) for name, value in _DEFAULTS.items())

    @classmethod
    def default_risk(cls) -> RiskParams:
        return RiskParams(
            atr_n=14,
            stop_atr=4.0,
            take_profit_atr=0.0,
            max_holding_bars=192,
            signal_exit_enabled=False,
            limit_entry=True,
            limit_timeout_bars=2,
            limit_require_through=True,
            limit_cancel_on_signal_gone=False,
            stop_slippage_mult=1.0,
            cooldown_bars=10,
            max_trades_per_day=4,
            max_cost_r=0.0,
            dynamic_trail_after_r=1.0,
            target_maker_exit=True,
            leverage=10.0,
            risk_per_trade=0.01,
        )

    @classmethod
    def risk_for_params(cls, params: dict[str, Any]) -> RiskParams:
        base = cls.default_risk()
        p = {**_DEFAULTS, **params}
        return replace(
            base,
            atr_n=int(p["atr_n"]),
            max_holding_bars=int(p["max_bars"]),
            limit_timeout_bars=int(p["limit_timeout"]),
            cooldown_bars=int(p["cooldown"]) + 2,
            max_trades_per_day=int(p["max_trades_day"]),
            dynamic_trail_after_r=(
                float(p["trail_after_r"]) if _parse_bool(p["trail"]) else 0.0
            ),
            dynamic_trail_breakeven=_parse_bool(p["trail_breakeven"]),
            dynamic_trail_lock_r=float(p["trail_lock_r"]),
        )

    @staticmethod
    def costs_from_params(params: dict[str, Any], *, funding_enabled: bool = True):
        """Cost model matching the strategy's own cost-gate assumptions."""
        from bot.backtest.costs import Costs

        resolved = {**_DEFAULTS, **params}
        return Costs(
            taker_fee_bps=float(resolved["fee_taker"]) * 10_000.0,
            maker_fee_bps=float(resolved["fee_maker"]) * 10_000.0,
            slippage_model="atr",
            slippage_atr_frac=float(resolved["slip_atr"]),
            funding_enabled=funding_enabled,
            funding_rate_8h_bps=float(resolved["funding_8h"]) * 10_000.0,
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        if "ts" not in df.columns:
            raise ValueError(f"{self.name}: frame missing 'ts' column")
        p = _resolve_params(self.params)
        n = len(df)
        if n == 0:
            empty_i = pd.Series(dtype="int8")
            empty_f = pd.Series(dtype="float64")
            empty_o = pd.Series(dtype="object")
            return Signals(
                empty_i,
                stop_price=empty_f,
                target_price=empty_f,
                limit_price=empty_f,
                score=empty_f,
                level_price=empty_f,
                level_strength=empty_f,
                level_type=empty_o,
                setup_type=empty_o,
                dynamic_stop_long=empty_f,
                dynamic_stop_short=empty_f,
                dynamic_target_long=empty_f,
                dynamic_target_short=empty_f,
                regime=empty_o,
            )

        ts_ms = df["ts"].to_numpy(dtype="int64")
        step_ms = int(ts_ms[1] - ts_ms[0]) if n > 1 else 900_000
        if step_ms <= 0:
            step_ms = 900_000
        opens = df["open"].to_numpy(dtype="float64")
        highs = df["high"].to_numpy(dtype="float64")
        lows = df["low"].to_numpy(dtype="float64")
        closes = df["close"].to_numpy(dtype="float64")
        volume = (
            df["volume"].to_numpy(dtype="float64")
            if "volume" in df.columns
            else np.zeros(n, dtype="float64")
        )
        atr_vals = _atr_series(df, p.atr_n).to_numpy(dtype="float64")
        dt_index = pd.to_datetime(ts_ms, unit="ms")
        dt_df = pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volume,
            },
            index=dt_index,
        )
        events = _build_events(dt_df, ts_ms, step_ms, p)
        bias = _trend_bias(dt_index, pd.Series(closes, index=dt_index))
        decay = np.exp(-np.arange(n + 1, dtype="float64") / float(p.halflife))

        position = np.zeros(n, dtype="int8")
        stop_arr = np.full(n, np.nan, dtype="float64")
        target_arr = np.full(n, np.nan, dtype="float64")
        limit_arr = np.full(n, np.nan, dtype="float64")
        score_arr = np.full(n, np.nan, dtype="float64")
        level_price_arr = np.full(n, np.nan, dtype="float64")
        level_strength_arr = np.full(n, np.nan, dtype="float64")
        level_type_arr = np.full(n, "", dtype=object)
        setup_arr = np.full(n, "", dtype=object)
        regime_arr = np.full(n, "", dtype=object)
        dyn_stop_long = np.full(n, np.nan, dtype="float64")
        dyn_stop_short = np.full(n, np.nan, dtype="float64")
        dyn_target_long = np.full(n, np.nan, dtype="float64")
        dyn_target_short = np.full(n, np.nan, dtype="float64")

        zones: list[_Zone] = []
        setups = set(p.setups)
        trend_with = p.trend == "with"
        entry_is_limit = p.entry_mode == "limit"
        trail_pad_mult = p.pad_atr + p.trail_buf_atr
        pad_atr = p.pad_atr
        sl_buf_atr = p.sl_buf_atr
        touch_buf_atr = p.touch_buf_atr
        break_buf_atr = p.break_buf_atr
        retest_window = p.retest_window
        min_strength = p.min_strength
        max_strength = p.max_strength
        tp_min_strength = p.tp_min_strength
        trail_min_strength = p.trail_min_strength
        trail_on = p.trail
        wick_frac = p.wick_frac
        tp_buf_atr = p.tp_buf_atr
        min_rr = p.min_rr
        max_rr = p.max_rr
        retarget_targets = p.retarget_targets
        max_risk_atr = p.max_risk_atr
        max_cost_r = p.max_cost_r
        fee_entry = (p.fee_maker + p.fee_taker) if entry_is_limit else 2.0 * p.fee_taker
        slip_mult = 1.0 if entry_is_limit else 2.0
        max_zone_age = p.max_zone_age
        max_dist_pct = p.max_dist_pct

        for i in range(n):
            a = float(atr_vals[i])
            o_i = float(opens[i])
            h_i = float(highs[i])
            l_i = float(lows[i])
            c_i = float(closes[i])
            a_eff = a if np.isfinite(a) else c_i * 0.003
            for px, weight in events.get(i, ()):
                _add_level(zones, px, weight, i, a_eff, p)

            bias_i = int(bias[i])
            regime_arr[i] = "bull" if bias_i > 0 else ("bear" if bias_i < 0 else "neutral")

            if np.isfinite(a) and a > 0 and zones:
                pad = pad_atr * a
                tb = touch_buf_atr * a
                trail_pad = trail_pad_mult * a
                tp_buf = tp_buf_atr * a
                bb = break_buf_atr * a
                rng = h_i - l_i
                do_sig = rng > 0
                lower_wick = min(o_i, c_i) - l_i
                upper_wick = h_i - max(o_i, c_i)

                up_min = np.inf
                dn_max = -np.inf
                trail_long_max = -np.inf
                trail_short_min = np.inf
                best: tuple[float, int, _Zone, str] | None = None

                for z in zones:
                    age = i - z.last
                    dec = float(decay[age]) if 0 <= age <= n else 0.0
                    base_touch = z.base + 0.5 * z.touches
                    s_pre = base_touch * dec
                    s_full = (base_touch - z.brk) * dec
                    zlo = z.lo - pad
                    zhi = z.hi + pad

                    if s_full >= tp_min_strength:
                        if zlo > c_i and zlo < up_min:
                            up_min = zlo
                        if zhi < c_i and zhi > dn_max:
                            dn_max = zhi
                    if trail_on and s_full >= trail_min_strength:
                        if z.side == 1 and zhi < c_i:
                            cand_trail = z.lo - trail_pad
                            if cand_trail > trail_long_max:
                                trail_long_max = cand_trail
                        elif z.side == -1 and zlo > c_i:
                            cand_trail = z.hi + trail_pad
                            if cand_trail < trail_short_min:
                                trail_short_min = cand_trail

                    if do_sig:
                        recent = (i - z.brk_i) <= retest_window
                        if z.side == 1 and not (trend_with and bias_i <= 0):
                            setup = "retest" if (recent and z.brk_dir == 1) else "reject"
                            if setup in setups:
                                s = s_pre if setup == "retest" else s_full
                                if (
                                    s >= min_strength
                                    and (max_strength <= 0 or s <= max_strength)
                                    and zlo - a <= l_i <= zhi + tb
                                    and c_i > zhi
                                    and c_i > o_i
                                    and lower_wick / rng >= wick_frac
                                    and (best is None or s > best[0])
                                ):
                                    best = (s, LONG, z, setup)
                        if z.side == -1 and not (trend_with and bias_i >= 0):
                            setup = "retest" if (recent and z.brk_dir == -1) else "reject"
                            if setup in setups:
                                s = s_pre if setup == "retest" else s_full
                                if (
                                    s >= min_strength
                                    and (max_strength <= 0 or s <= max_strength)
                                    and zlo - tb <= h_i <= zhi + a
                                    and c_i < zlo
                                    and c_i < o_i
                                    and upper_wick / rng >= wick_frac
                                    and (best is None or s > best[0])
                                ):
                                    best = (s, SHORT, z, setup)

                    # Update this zone's state with bar i after its old state
                    # has been used for the signal/dynamic levels above.
                    if z.side == 0:
                        if c_i > zhi:
                            z.side = 1
                        elif c_i < zlo:
                            z.side = -1
                    elif z.side == 1 and c_i < zlo - bb:
                        z.side = -1
                        z.brk += 1
                        z.brk_i = i
                        z.brk_dir = -1
                    elif z.side == -1 and c_i > zhi + bb:
                        z.side = 1
                        z.brk += 1
                        z.brk_i = i
                        z.brk_dir = 1
                    if h_i >= zlo and l_i <= zhi and i - z.last > 6:
                        z.touches += 1
                        z.last = i

                if retarget_targets:
                    if up_min < np.inf:
                        dyn_target_long[i] = up_min - tp_buf
                    if dn_max > -np.inf:
                        dyn_target_short[i] = dn_max + tp_buf
                if trail_long_max > -np.inf:
                    dyn_stop_long[i] = trail_long_max
                if trail_short_min < np.inf:
                    dyn_stop_short[i] = trail_short_min

                if best is not None:
                    s_val, side, z, setup = best
                    if side == LONG:
                        sl = min(l_i, z.lo - pad) - sl_buf_atr * a
                        tp = (up_min - tp_buf) if up_min < np.inf else float("nan")
                    else:
                        sl = max(h_i, z.hi + pad) + sl_buf_atr * a
                        tp = (dn_max + tp_buf) if dn_max > -np.inf else float("nan")
                    plan_ok = np.isfinite(tp)
                    if plan_ok:
                        risk_dist = side * (c_i - sl)
                        reward_dist = side * (tp - c_i)
                        if (
                            risk_dist <= 0
                            or risk_dist > max_risk_atr * a
                            or reward_dist / risk_dist < min_rr
                            or (max_rr > 0 and reward_dist / risk_dist > max_rr)
                        ):
                            plan_ok = False
                        else:
                            slips = p.slip_atr * a * slip_mult
                            if (fee_entry * c_i + slips) / risk_dist > max_cost_r:
                                plan_ok = False
                    if plan_ok:
                        position[i] = side
                        stop_arr[i] = sl
                        target_arr[i] = tp
                        limit_arr[i] = c_i if entry_is_limit else np.nan
                        score_arr[i] = s_val
                        level_price_arr[i] = 0.5 * (z.lo + z.hi)
                        level_strength_arr[i] = s_val
                        level_type_arr[i] = "sr_zone"
                        setup_arr[i] = setup
            else:
                # No signal/dynamic levels are available (ATR warm-up or no
                # zones), but zone state still advances with bar i.
                pad_s = pad_atr * a_eff
                bb = break_buf_atr * a_eff
                for z in zones:
                    zlo = z.lo - pad_s
                    zhi = z.hi + pad_s
                    if z.side == 0:
                        if c_i > zhi:
                            z.side = 1
                        elif c_i < zlo:
                            z.side = -1
                    elif z.side == 1 and c_i < zlo - bb:
                        z.side = -1
                        z.brk += 1
                        z.brk_i = i
                        z.brk_dir = -1
                    elif z.side == -1 and c_i > zhi + bb:
                        z.side = 1
                        z.brk += 1
                        z.brk_i = i
                        z.brk_dir = 1
                    if h_i >= zlo and l_i <= zhi and i - z.last > 6:
                        z.touches += 1
                        z.last = i
            if i % 96 == 0:
                zones[:] = [
                    z
                    for z in zones
                    if i - z.last <= max_zone_age
                    and abs((z.lo + z.hi) / 2.0 - c_i) / c_i <= max_dist_pct
                ]

        return Signals(
            pd.Series(position, index=df.index, dtype="int8"),
            stop_atr=None,
            take_profit_atr=None,
            limit_price=pd.Series(limit_arr, index=df.index, dtype="float64"),
            score=pd.Series(score_arr, index=df.index, dtype="float64"),
            stop_price=pd.Series(stop_arr, index=df.index, dtype="float64"),
            target_price=pd.Series(target_arr, index=df.index, dtype="float64"),
            level_price=pd.Series(level_price_arr, index=df.index, dtype="float64"),
            level_strength=pd.Series(level_strength_arr, index=df.index, dtype="float64"),
            level_type=pd.Series(level_type_arr, index=df.index, dtype=object),
            setup_type=pd.Series(setup_arr, index=df.index, dtype=object),
            dynamic_stop_long=pd.Series(dyn_stop_long, index=df.index, dtype="float64"),
            dynamic_stop_short=pd.Series(dyn_stop_short, index=df.index, dtype="float64"),
            dynamic_target_long=pd.Series(dyn_target_long, index=df.index, dtype="float64"),
            dynamic_target_short=pd.Series(dyn_target_short, index=df.index, dtype="float64"),
            regime=pd.Series(regime_arr, index=df.index, dtype=object),
        )
