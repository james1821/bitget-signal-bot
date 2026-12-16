"""Support/resistance setups on 15m BTCUSDT perpetual futures.

The strategy reads causal level columns produced by
:func:`bot.features.sr_levels.build_sr_features` and context columns from
:func:`bot.features.sr_levels.build_context_features`. It emits pulse entry
signals (``position`` is the entry side only on the trigger bar) together with
absolute stop and target prices, so the engine can hold the trade until a
structural exit rather than closing on the next bar's signal state.

Setups
------
A. ``bounce``: price tags a strong zone and closes back out with a rejection
   candle.
B. ``breakout``: a strong zone is broken with expansion, then price retests the
   flipped zone and holds it.
C. ``sweep``: price wicks through the far edge of a zone and closes back inside
   it (false breakout / liquidity sweep).

All setups use a stop beyond the zone far edge, widened to at least
``k_atr * ATR(14)``, and target the next opposing strong zone subject to
``min_rr``. The engine applies the cost gate, fees, slippage, funding,
cooldowns and partial/trailing exits.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from bot.features.indicators import atr
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy

DAY_MS = 86_400_000


def _default_specs() -> tuple[ParamSpec, ...]:
    defaults = {
        "setup_mode": "bounce",
        "direction_mode": "both",
        "min_rr": 2.0,
        "k_atr": 2.0,
        "buffer_atr": 0.25,
        "min_zone_strength": 2.0,
        "min_target_strength": 1.0,
        "entry_edge": "near",
        "min_wick_atr": 0.0,
        "breakout_buffer_atr": 0.5,
        "expansion_mult": 1.2,
        "retest_window_bars": 16,
        "retest_tol_atr": 0.1,
        "limit_offset_atr": 0.05,
        "min_vol_pct": 0.0,
        "min_adx": 0.0,
        "max_adx": 0.0,
        "regime_mode": "all",
        "htf_bias_filter": "none",
        "avoid_funding_bars": 0,
        "n_levels": 3,
        "sweep_wick_atr": 0.0,
    }
    return tuple(ParamSpec(name, (value,)) for name, value in defaults.items())


class SRPerpStrategy(Strategy):
    name = "sr_perp"
    display_name = "S/R Perp 15m"
    description = (
        "Causal support/resistance bounce, sweep and breakout-retest setups on "
        "15m BTCUSDT perpetuals with structural stops and next-zone targets."
    )
    indicator_label = "S/R zones"
    prefers_intraday = True

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return _default_specs()

    @classmethod
    def default_risk(cls) -> RiskParams:
        return RiskParams(
            atr_n=14,
            stop_atr=2.0,
            take_profit_atr=0.0,
            max_holding_bars=192,
            signal_exit_enabled=False,
            limit_entry=True,
            limit_require_through=True,
            limit_cancel_on_signal_gone=False,
            stop_floor_atr=2.0,
            stop_slippage_mult=2.0,
            leverage=10.0,
            risk_per_trade=0.01,
            max_cost_r=0.15,
        )

    @staticmethod
    def _col(frame: pd.DataFrame, name: str, default: float) -> np.ndarray:
        if name in frame.columns:
            return frame[name].to_numpy(dtype="float64")
        return np.full(len(frame), default, dtype="float64")

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        if "sup0_upper" not in df.columns:
            # Allow callers that only have raw OHLCV (CLI, dashboard tester,
            # generic strategy tests) to run the strategy by building the same
            # causal level/context columns the research pipeline uses.
            from bot.features.sr_levels import (
                SRConfig,
                build_context_features,
                build_sr_features,
            )

            df = build_context_features(build_sr_features(df, cfg=SRConfig()))
        resolved = risk or RiskParams()
        n = len(df)
        p = self.params
        setup_mode = str(p["setup_mode"])
        direction_mode = str(p["direction_mode"])
        min_rr = float(p["min_rr"])
        k_atr = float(p["k_atr"])
        buffer_atr = float(p["buffer_atr"])
        min_zone_strength = float(p["min_zone_strength"])
        min_target_strength = float(p["min_target_strength"])
        entry_edge = str(p["entry_edge"])
        min_wick_atr = float(p["min_wick_atr"])
        breakout_buffer_atr = float(p["breakout_buffer_atr"])
        expansion_mult = float(p["expansion_mult"])
        retest_window = int(p["retest_window_bars"])
        retest_tol_atr = float(p["retest_tol_atr"])
        limit_offset_atr = float(p["limit_offset_atr"])
        min_vol_pct = float(p["min_vol_pct"])
        min_adx = float(p["min_adx"])
        max_adx = float(p["max_adx"])
        regime_mode = str(p["regime_mode"])
        htf_bias_filter = str(p["htf_bias_filter"])
        avoid_funding_bars = int(p["avoid_funding_bars"])
        n_levels = int(p["n_levels"])
        sweep_wick_atr = float(p["sweep_wick_atr"])

        setup_mode_l = setup_mode.lower()
        if setup_mode_l in {"all", "bounce_sweep_all"}:
            setups = {"bounce", "sweep", "breakout"}
        elif setup_mode_l == "bounce_sweep":
            setups = {"bounce", "sweep"}
        elif setup_mode_l == "bounce_breakout":
            setups = {"bounce", "breakout"}
        elif setup_mode_l == "sweep_breakout":
            setups = {"sweep", "breakout"}
        else:
            setups = {setup_mode_l}

        ts = df["ts"].to_numpy(dtype="int64")
        opens = df["open"].to_numpy(dtype="float64")
        highs = df["high"].to_numpy(dtype="float64")
        lows = df["low"].to_numpy(dtype="float64")
        closes = df["close"].to_numpy(dtype="float64")
        atr_vals = (
            df["atr14"].to_numpy(dtype="float64")
            if "atr14" in df.columns
            else atr(df["high"], df["low"], df["close"], resolved.atr_n).to_numpy(dtype="float64")
        )
        atr_pct = self._col(df, "atr_pct", 0.0)
        adx_vals = self._col(df, "adx14", 0.0)
        volume_ratio = self._col(df, "volume_ratio", 1.0)
        regime = (
            df["regime"].astype(object).to_numpy()
            if "regime" in df.columns
            else np.full(n, "", dtype=object)
        )
        bias_1h = (
            df["htf_1H_bias"].astype(object).to_numpy()
            if "htf_1H_bias" in df.columns
            else np.full(n, "neutral", dtype=object)
        )
        bias_4h = (
            df["htf_4H_bias"].astype(object).to_numpy()
            if "htf_4H_bias" in df.columns
            else np.full(n, "neutral", dtype=object)
        )

        def level_array(side: str, k: int, field: str, numeric: bool = True):
            col = f"{side}{k}_{field}"
            if col not in df.columns:
                return None
            if numeric:
                return df[col].to_numpy(dtype="float64")
            return df[col].astype(object).to_numpy()

        sup = [
            {
                "upper": level_array("sup", k, "upper"),
                "lower": level_array("sup", k, "lower"),
                "strength": level_array("sup", k, "strength"),
                "type": level_array("sup", k, "type", numeric=False),
                "id": level_array("sup", k, "id"),
            }
            for k in range(n_levels)
        ]
        res = [
            {
                "upper": level_array("res", k, "upper"),
                "lower": level_array("res", k, "lower"),
                "strength": level_array("res", k, "strength"),
                "type": level_array("res", k, "type", numeric=False),
                "id": level_array("res", k, "id"),
            }
            for k in range(n_levels)
        ]

        position = np.zeros(n, dtype="int8")
        stop_arr = np.full(n, np.nan, dtype="float64")
        target_arr = np.full(n, np.nan, dtype="float64")
        limit_arr = np.full(n, np.nan, dtype="float64")
        score_arr = np.full(n, np.nan, dtype="float64")
        level_price_arr = np.full(n, np.nan, dtype="float64")
        level_strength_arr = np.full(n, np.nan, dtype="float64")
        level_type_arr = np.full(n, "", dtype=object)
        setup_arr = np.full(n, "", dtype=object)

        # zone_id -> dict(dir, bar, upper, lower, strength, type, center)
        broken: dict[int, dict] = {}

        def pass_context_filters(i: int, side: int, setup_type: str) -> bool:
            if min_vol_pct > 0 and not (np.isfinite(atr_pct[i]) and atr_pct[i] >= min_vol_pct):
                return False
            if min_adx > 0 and not (np.isfinite(adx_vals[i]) and adx_vals[i] >= min_adx):
                return False
            if max_adx > 0 and not (np.isfinite(adx_vals[i]) and adx_vals[i] <= max_adx):
                return False
            if regime_mode == "trend" and not str(regime[i]).startswith("trend"):
                return False
            if regime_mode == "range" and str(regime[i]) != "range":
                return False
            if regime_mode == "setup_aware":
                if setup_type in {"bounce", "sweep"} and str(regime[i]) != "range":
                    return False
                if setup_type == "breakout" and not str(regime[i]).startswith("trend"):
                    return False
            if htf_bias_filter != "none":
                want_long = side == LONG
                b1 = str(bias_1h[i])
                b4 = str(bias_4h[i])
                if htf_bias_filter == "1h":
                    ok = (b1 == "bull") if want_long else (b1 == "bear")
                elif htf_bias_filter == "4h":
                    ok = (b4 == "bull") if want_long else (b4 == "bear")
                elif htf_bias_filter == "both":
                    ok = ((b1 == "bull" and b4 == "bull") if want_long else (b1 == "bear" and b4 == "bear"))
                elif htf_bias_filter == "1h_or_4h":
                    ok = ((b1 == "bull" or b4 == "bull") if want_long else (b1 == "bear" or b4 == "bear"))
                else:
                    ok = True
                if not ok:
                    return False
            if avoid_funding_bars > 0:
                # Entry is next bar; skip entries close to 00/08/16 UTC funding.
                next_ts = int(ts[i]) + 900_000
                hour_ms = next_ts % DAY_MS
                for funding_hour in (0, 8, 16):
                    target = funding_hour * 3_600_000
                    diff = min(
                        abs(hour_ms - target),
                        DAY_MS - abs(hour_ms - target),
                    )
                    if diff <= avoid_funding_bars * 900_000:
                        return False
            return True

        def next_target(i: int, side: int, ref_price: float, risk_dist: float):
            if side == LONG:
                for k in range(n_levels):
                    s = res[k]["strength"]
                    lo = res[k]["lower"]
                    if s is None or lo is None:
                        continue
                    if not np.isfinite(s[i]) or not np.isfinite(lo[i]):
                        continue
                    if s[i] < min_target_strength:
                        continue
                    target = float(lo[i])
                    if target <= ref_price:
                        continue
                    rr = (target - ref_price) / risk_dist
                    if rr >= min_rr:
                        return target
                    return None
            else:
                for k in range(n_levels):
                    s = sup[k]["strength"]
                    hi = sup[k]["upper"]
                    if s is None or hi is None:
                        continue
                    if not np.isfinite(s[i]) or not np.isfinite(hi[i]):
                        continue
                    if s[i] < min_target_strength:
                        continue
                    target = float(hi[i])
                    if target >= ref_price:
                        continue
                    rr = (ref_price - target) / risk_dist
                    if rr >= min_rr:
                        return target
                    return None
            return None

        def build_signal(
            i: int,
            side: int,
            setup_type: str,
            zone_upper: float,
            zone_lower: float,
            zone_strength: float,
            zone_type: str,
            far_edge: float,
        ):
            atr_i = float(atr_vals[i])
            if not np.isfinite(atr_i) or atr_i <= 0:
                return None
            if not pass_context_filters(i, side, setup_type):
                return None
            if direction_mode == "long" and side != LONG:
                return None
            if direction_mode == "short" and side != SHORT:
                return None
            if resolved.limit_entry:
                if entry_edge == "mid":
                    raw_limit = 0.5 * (zone_upper + zone_lower)
                else:
                    raw_limit = zone_upper if side == LONG else zone_lower
                if side == LONG:
                    limit_px = min(raw_limit, closes[i] - limit_offset_atr * atr_i)
                else:
                    limit_px = max(raw_limit, closes[i] + limit_offset_atr * atr_i)
                if not np.isfinite(limit_px) or limit_px <= 0:
                    return None
                ref_price = float(limit_px)
            else:
                limit_px = float("nan")
                ref_price = float(closes[i])
            if side == LONG:
                raw_stop = far_edge - buffer_atr * atr_i
                risk_dist = max(ref_price - raw_stop, k_atr * atr_i)
                if risk_dist <= 0:
                    return None
                stop_px = ref_price - risk_dist
            else:
                raw_stop = far_edge + buffer_atr * atr_i
                risk_dist = max(raw_stop - ref_price, k_atr * atr_i)
                if risk_dist <= 0:
                    return None
                stop_px = ref_price + risk_dist
            target_px = next_target(i, side, ref_price, risk_dist)
            if target_px is None:
                return None
            return {
                "side": side,
                "setup": setup_type,
                "stop": stop_px,
                "target": target_px,
                "limit": limit_px,
                "ref": ref_price,
                "score": zone_strength,
                "level_price": 0.5 * (zone_upper + zone_lower),
                "level_strength": zone_strength,
                "level_type": zone_type,
            }

        for i in range(n):
            atr_i = float(atr_vals[i])
            if not np.isfinite(atr_i) or atr_i <= 0:
                continue
            high_i = float(highs[i])
            low_i = float(lows[i])
            open_i = float(opens[i])
            close_i = float(closes[i])
            lower_wick = min(open_i, close_i) - low_i
            upper_wick = high_i - max(open_i, close_i)
            bar_range = high_i - low_i

            # Retests of previously broken zones (must be on a later bar).
            retest_candidates: list[dict] = []
            for zid in list(broken.keys()):
                z = broken[zid]
                if i <= z["bar"] or i - z["bar"] > retest_window:
                    broken.pop(zid, None)
                    continue
                if z["dir"] == LONG:
                    if close_i < z["lower"] - buffer_atr * atr_i:
                        broken.pop(zid, None)
                        continue
                    if (
                        low_i <= z["upper"] + retest_tol_atr * atr_i
                        and close_i >= z["upper"]
                        and close_i > open_i
                    ):
                        cand = build_signal(
                            i,
                            LONG,
                            "breakout",
                            z["upper"],
                            z["lower"],
                            z["strength"],
                            z["type"],
                            z["lower"],
                        )
                        if cand is not None:
                            retest_candidates.append(cand)
                        broken.pop(zid, None)
                else:
                    if close_i > z["upper"] + buffer_atr * atr_i:
                        broken.pop(zid, None)
                        continue
                    if (
                        high_i >= z["lower"] - retest_tol_atr * atr_i
                        and close_i <= z["lower"]
                        and close_i < open_i
                    ):
                        cand = build_signal(
                            i,
                            SHORT,
                            "breakout",
                            z["upper"],
                            z["lower"],
                            z["strength"],
                            z["type"],
                            z["upper"],
                        )
                        if cand is not None:
                            retest_candidates.append(cand)
                        broken.pop(zid, None)

            candidates: list[dict] = list(retest_candidates)

            # Bounce and sweep setups against current causal levels.
            if "bounce" in setups or "sweep" in setups:
                for k in range(n_levels):
                    # Long at support.
                    su = sup[k]
                    if su["upper"] is not None and su["lower"] is not None and su["strength"] is not None:
                        up = su["upper"][i]
                        lo = su["lower"][i]
                        st = su["strength"][i]
                        if np.isfinite(up) and np.isfinite(lo) and np.isfinite(st) and st >= min_zone_strength:
                            typ = str(su["type"][i]) if su["type"] is not None else "support"
                            if "bounce" in setups:
                                rejection = close_i > open_i and lower_wick >= min_wick_atr * atr_i
                                if low_i <= up and close_i >= up and rejection:
                                    cand = build_signal(i, LONG, "bounce", float(up), float(lo), float(st), typ, float(lo))
                                    if cand is not None:
                                        candidates.append(cand)
                            if "sweep" in setups:
                                if (
                                    low_i < lo - sweep_wick_atr * atr_i
                                    and close_i > lo
                                    and close_i > open_i
                                ):
                                    far = min(float(lo), low_i)
                                    cand = build_signal(i, LONG, "sweep", float(up), float(lo), float(st), typ, far)
                                    if cand is not None:
                                        candidates.append(cand)
                    # Short at resistance.
                    re = res[k]
                    if re["upper"] is not None and re["lower"] is not None and re["strength"] is not None:
                        up = re["upper"][i]
                        lo = re["lower"][i]
                        st = re["strength"][i]
                        if np.isfinite(up) and np.isfinite(lo) and np.isfinite(st) and st >= min_zone_strength:
                            typ = str(re["type"][i]) if re["type"] is not None else "resistance"
                            if "bounce" in setups:
                                rejection = close_i < open_i and upper_wick >= min_wick_atr * atr_i
                                if high_i >= lo and close_i <= lo and rejection:
                                    cand = build_signal(i, SHORT, "bounce", float(up), float(lo), float(st), typ, float(up))
                                    if cand is not None:
                                        candidates.append(cand)
                            if "sweep" in setups:
                                if (
                                    high_i > up + sweep_wick_atr * atr_i
                                    and close_i < up
                                    and close_i < open_i
                                ):
                                    far = max(float(up), high_i)
                                    cand = build_signal(i, SHORT, "sweep", float(up), float(lo), float(st), typ, far)
                                    if cand is not None:
                                        candidates.append(cand)

            if candidates:
                # Highest zone strength wins; ties keep the first (retest first).
                best = max(candidates, key=lambda c: c["score"])
                position[i] = best["side"]
                stop_arr[i] = best["stop"]
                target_arr[i] = best["target"]
                limit_arr[i] = best["limit"]
                score_arr[i] = best["score"]
                level_price_arr[i] = best["level_price"]
                level_strength_arr[i] = best["level_strength"]
                level_type_arr[i] = best["level_type"]
                setup_arr[i] = best["setup"]

            # Detect new breakouts using the previous bar's level map, so a zone
            # that flipped role at this bar's close is still seen as broken.
            if "breakout" in setups and i > 0 and bar_range >= expansion_mult * atr_i:
                prev = i - 1
                for k in range(n_levels):
                    re = res[k]
                    if re["upper"] is not None and re["lower"] is not None and re["strength"] is not None and re["id"] is not None:
                        up = re["upper"][prev]
                        lo = re["lower"][prev]
                        st = re["strength"][prev]
                        zid_val = re["id"][prev]
                        if (
                            np.isfinite(up)
                            and np.isfinite(lo)
                            and np.isfinite(st)
                            and np.isfinite(zid_val)
                            and st >= min_zone_strength
                            and close_i > up + breakout_buffer_atr * atr_i
                            and close_i > open_i
                        ):
                            zid = int(zid_val)
                            if zid not in broken:
                                broken[zid] = {
                                    "dir": LONG,
                                    "bar": i,
                                    "upper": float(up),
                                    "lower": float(lo),
                                    "strength": float(st),
                                    "type": str(re["type"][prev]) if re["type"] is not None else "resistance",
                                }
                    su = sup[k]
                    if su["upper"] is not None and su["lower"] is not None and su["strength"] is not None and su["id"] is not None:
                        up = su["upper"][prev]
                        lo = su["lower"][prev]
                        st = su["strength"][prev]
                        zid_val = su["id"][prev]
                        if (
                            np.isfinite(up)
                            and np.isfinite(lo)
                            and np.isfinite(st)
                            and np.isfinite(zid_val)
                            and st >= min_zone_strength
                            and close_i < lo - breakout_buffer_atr * atr_i
                            and close_i < open_i
                        ):
                            zid = int(zid_val)
                            if zid not in broken:
                                broken[zid] = {
                                    "dir": SHORT,
                                    "bar": i,
                                    "upper": float(up),
                                    "lower": float(lo),
                                    "strength": float(st),
                                    "type": str(su["type"][prev]) if su["type"] is not None else "support",
                                }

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
        )
