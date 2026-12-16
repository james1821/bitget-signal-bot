"""Causal support/resistance level engine.

Design goals
------------
* **No look-ahead.** A fractal pivot at bar ``i`` only becomes a known level at
  the close of bar ``i + right``. Zones are created/updated at that confirmation
  timestamp and are only visible to signals computed on bars that close at or
  after it.
* **Zones, not lines.** Pivots within ``tol_atr * ATR(14)`` are clustered into a
  zone with an upper and lower bound. Strength combines touch count, reaction
  size, volume, recency decay and the timeframe the level came from.
* **Lifecycle.** A zone flips role when price closes beyond it by a buffer, is
  invalidated after too many flips or after its maximum age.
* **Optional level families.** Higher-timeframe swing zones, previous
  day/week/month high/low/close, weekly/monthly open, round numbers, rolling
  volume-profile POC/VAH/VAL, anchored VWAP from daily swings and previous
  session highs/lows are each toggleable so their incremental value can be
  measured separately.

The public entry point is :func:`build_sr_features`, which returns a copy of
the 15m execution frame with causal nearest-support/resistance columns attached.
"""

from __future__ import annotations

import bisect
import heapq
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.features.advanced import adx
from bot.features.indicators import atr, ema, sma

DAY_MS = 86_400_000
EXEC_INTERVAL_MS = 900_000


@dataclass(frozen=True)
class SRConfig:
    # Fractal pivot confirmation: `left` bars before and `right` bars after.
    left: int = 5
    right: int = 5
    # Clustering tolerance and zone padding, in ATR(14) units.
    tol_atr: float = 0.75
    zone_pad_atr: float = 0.15
    # Recency decay and maximum zone age, measured in bars of the source tf.
    decay_bars: int = 500
    max_age_bars: int = 1500
    # Lifecycle: close beyond zone by flip_buffer_atr * ATR flips the role.
    flip_buffer_atr: float = 0.5
    max_flips: int = 2
    n_levels: int = 3
    # Level families.
    use_htf: bool = True
    use_prev_levels: bool = True
    use_round: bool = False
    round_steps: tuple[float, ...] = (1000.0, 500.0)
    round_weight: float = 1.5
    use_volume_profile: bool = False
    vp_lookback_days: int = 30
    vp_bins: int = 50
    use_avwap: bool = False
    avwap_weight: float = 1.5
    use_session: bool = False
    session_hours: int = 8
    # Timeframe weights for the strength score.
    tf_weights: tuple[tuple[str, float], ...] = (
        ("15m", 1.0),
        ("1H", 1.5),
        ("4H", 2.0),
        ("1D", 3.0),
    )
    # Strength aggregation across touches: sum | max | recency | sqrt_sum.
    strength_mode: str = "sum"
    # Static level base strengths.
    prev_day_weight: float = 1.5
    prev_week_weight: float = 2.0
    prev_month_weight: float = 2.5
    open_weight: float = 1.8
    vp_poc_weight: float = 2.0
    vp_va_weight: float = 1.5
    session_weight: float = 1.2

    def tf_weight(self, timeframe: str) -> float:
        for name, weight in self.tf_weights:
            if name == timeframe:
                return weight
        return 1.0


@dataclass(slots=True)
class Pivot:
    ts_close: int
    confirm_ts: int
    price: float
    kind: str  # "high" or "low"
    atr: float
    score: float
    timeframe: str


@dataclass(slots=True)
class Zone:
    zone_id: int
    timeframe: str
    level_type: str
    lower: float
    upper: float
    created_ts: int
    expiry_ts: int
    touches: list[tuple[int, float]]
    role: str
    tf_weight: float
    flips: int = 0
    active: bool = True

    @property
    def center(self) -> float:
        return 0.5 * (self.lower + self.upper)


@dataclass(slots=True)
class ZoneEvent:
    event_ts: int
    zone_id: int
    timeframe: str
    level_type: str
    lower: float
    upper: float
    expiry_ts: int
    touch_ts: int
    touch_score: float
    tf_weight: float
    default_role: str
    is_new: bool


@dataclass(slots=True)
class ZoneMeta:
    zone_id: int
    timeframe: str
    level_type: str
    created_ts: int
    default_role: str
    tf_weight: float


def resample_utc(frame: pd.DataFrame, step_ms: int) -> pd.DataFrame:
    """Aggregate a 15m UTC frame to UTC-aligned bars of length ``step_ms``."""
    ts = frame["ts"].to_numpy(dtype="int64")
    bucket = (ts // step_ms) * step_ms
    tmp = pd.DataFrame(
        {
            "bucket": bucket,
            "open": frame["open"].to_numpy(dtype="float64"),
            "high": frame["high"].to_numpy(dtype="float64"),
            "low": frame["low"].to_numpy(dtype="float64"),
            "close": frame["close"].to_numpy(dtype="float64"),
            "volume": frame["volume"].to_numpy(dtype="float64")
            if "volume" in frame.columns
            else np.ones(len(frame)),
        }
    )
    agg = (
        tmp.groupby("bucket", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
        .rename(columns={"bucket": "ts"})
    )
    return agg


def _rolling_prior_max(values: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(values)
    return s.rolling(n, min_periods=n).max().shift(1).to_numpy(dtype="float64")


def _rolling_future_max(values: np.ndarray, n: int) -> np.ndarray:
    rev = pd.Series(values[::-1])
    out = rev.rolling(n, min_periods=n).max().shift(1).to_numpy(dtype="float64")[::-1]
    return out


def _rolling_prior_min(values: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(values)
    return s.rolling(n, min_periods=n).min().shift(1).to_numpy(dtype="float64")


def _rolling_future_min(values: np.ndarray, n: int) -> np.ndarray:
    rev = pd.Series(values[::-1])
    return rev.rolling(n, min_periods=n).min().shift(1).to_numpy(dtype="float64")[::-1]


def find_pivots(
    frame: pd.DataFrame, *, timeframe: str, interval_ms: int, left: int, right: int
) -> list[Pivot]:
    """Find fractal highs/lows and their confirmation timestamps."""
    if len(frame) < left + right + 2:
        return []
    ts = frame["ts"].to_numpy(dtype="int64")
    high = frame["high"].to_numpy(dtype="float64")
    low = frame["low"].to_numpy(dtype="float64")
    close = frame["close"].to_numpy(dtype="float64")
    volume = (
        frame["volume"].to_numpy(dtype="float64")
        if "volume" in frame.columns
        else np.ones(len(frame), dtype="float64")
    )
    atr_vals = atr(frame["high"], frame["low"], frame["close"], 14).to_numpy(dtype="float64")
    vol_mean = pd.Series(volume).rolling(20, min_periods=5).mean().to_numpy(dtype="float64")
    left_max = _rolling_prior_max(high, left)
    right_max = _rolling_future_max(high, right)
    left_min = _rolling_prior_min(low, left)
    right_min = _rolling_future_min(low, right)
    is_high = (high > left_max) & (high > right_max)
    is_low = (low < left_min) & (low < right_min)
    idx = np.flatnonzero((is_high | is_low) & np.isfinite(atr_vals) & (atr_vals > 0))
    pivots: list[Pivot] = []
    for i in idx:
        i = int(i)
        if i - left < 0 or i + right >= len(frame):
            continue
        a = float(atr_vals[i])
        if not np.isfinite(a) or a <= 0:
            continue
        kind = "high" if bool(is_high[i]) else "low"
        if kind == "high":
            reaction = (high[i] - float(low[i + 1 : i + right + 1].min())) / a
            wick = (high[i] - max(float(frame["open"].iloc[i]), float(close[i]))) / a
        else:
            reaction = (float(high[i + 1 : i + right + 1].max()) - low[i]) / a
            wick = (min(float(frame["open"].iloc[i]), float(close[i])) - low[i]) / a
        reaction = float(np.clip(reaction, 0.0, 3.0))
        wick = float(np.clip(wick, 0.0, 2.0))
        vm = vol_mean[i]
        vol_ratio = float(np.clip(volume[i] / vm, 0.5, 2.5)) if np.isfinite(vm) and vm > 0 else 1.0
        score = 1.0 + 0.5 * reaction + 0.25 * wick + 0.25 * vol_ratio
        confirm_idx = i + right
        pivots.append(
            Pivot(
                ts_close=int(ts[i] + interval_ms),
                confirm_ts=int(ts[confirm_idx] + interval_ms),
                price=float(high[i] if kind == "high" else low[i]),
                kind=kind,
                atr=a,
                score=float(score),
                timeframe=timeframe,
            )
        )
    return pivots


def build_swing_events(
    pivots: list[Pivot],
    *,
    cfg: SRConfig,
    interval_ms: int,
    next_zone_id: int,
) -> tuple[list[ZoneEvent], int]:
    """Cluster pivots causally into zones and emit creation/update events."""
    pivots = sorted(pivots, key=lambda p: (p.confirm_ts, p.price))
    max_age_ms = cfg.max_age_bars * interval_ms
    events: list[ZoneEvent] = []
    # cluster id -> dict(lower, upper, created_ts, touches, kind, tf)
    clusters: dict[int, dict] = {}
    active_ids: list[int] = []  # chronological creation order
    zone_id = next_zone_id
    for p in pivots:
        tol = max(cfg.tol_atr * p.atr, p.price * 1e-6)
        pad = max(cfg.zone_pad_atr * p.atr, p.price * 1e-6)
        best_id: int | None = None
        best_dist = float("inf")
        # Newest clusters first; stop once outside the max age window.
        for cid in reversed(active_ids):
            c = clusters[cid]
            if p.confirm_ts - c["created_ts"] > max_age_ms:
                break
            lo = c["lower"] - tol
            hi = c["upper"] + tol
            if lo <= p.price <= hi:
                dist = 0.0 if c["lower"] <= p.price <= c["upper"] else min(
                    abs(p.price - c["lower"]), abs(p.price - c["upper"])
                )
                if dist < best_dist:
                    best_dist = dist
                    best_id = cid
        if best_id is not None:
            c = clusters[best_id]
            old_lo, old_hi = c["lower"], c["upper"]
            new_lo = min(old_lo, p.price - pad)
            new_hi = max(old_hi, p.price + pad)
            c["lower"] = new_lo
            c["upper"] = new_hi
            c["touches"].append((p.ts_close, p.score))
            if c["kind"] != p.kind:
                c["kind"] = "mixed"
            level_type = f"{p.timeframe}_swing_{c['kind']}"
            events.append(
                ZoneEvent(
                    event_ts=p.confirm_ts,
                    zone_id=best_id,
                    timeframe=p.timeframe,
                    level_type=level_type,
                    lower=new_lo,
                    upper=new_hi,
                    expiry_ts=c["expiry_ts"],
                    touch_ts=p.ts_close,
                    touch_score=p.score,
                    tf_weight=cfg.tf_weight(p.timeframe),
                    default_role=c["default_role"],
                    is_new=False,
                )
            )
        else:
            cid = zone_id
            zone_id += 1
            default_role = "resistance" if p.kind == "high" else "support"
            clusters[cid] = {
                "lower": p.price - pad,
                "upper": p.price + pad,
                "created_ts": p.confirm_ts,
                "expiry_ts": p.confirm_ts + max_age_ms,
                "touches": [(p.ts_close, p.score)],
                "kind": p.kind,
                "default_role": default_role,
            }
            active_ids.append(cid)
            events.append(
                ZoneEvent(
                    event_ts=p.confirm_ts,
                    zone_id=cid,
                    timeframe=p.timeframe,
                    level_type=f"{p.timeframe}_swing_{p.kind}",
                    lower=p.price - pad,
                    upper=p.price + pad,
                    expiry_ts=p.confirm_ts + max_age_ms,
                    touch_ts=p.ts_close,
                    touch_score=p.score,
                    tf_weight=cfg.tf_weight(p.timeframe),
                    default_role=default_role,
                    is_new=True,
                )
            )
    return events, zone_id


def _daily_utc(frame: pd.DataFrame) -> pd.DataFrame:
    day = frame["ts"].to_numpy(dtype="int64") // DAY_MS
    tmp = pd.DataFrame(
        {
            "day": day,
            "open": frame["open"].to_numpy(dtype="float64"),
            "high": frame["high"].to_numpy(dtype="float64"),
            "low": frame["low"].to_numpy(dtype="float64"),
            "close": frame["close"].to_numpy(dtype="float64"),
            "volume": frame["volume"].to_numpy(dtype="float64")
            if "volume" in frame.columns
            else np.ones(len(frame)),
        }
    )
    return (
        tmp.groupby("day", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
    )


def build_time_level_events(
    frame: pd.DataFrame,
    *,
    cfg: SRConfig,
    next_zone_id: int,
) -> tuple[list[ZoneEvent], int]:
    """Previous day/week/month H/L/C, weekly/monthly open and session H/L."""
    if not cfg.use_prev_levels and not cfg.use_session:
        return [], next_zone_id
    daily = _daily_utc(frame)
    events: list[ZoneEvent] = []
    zone_id = next_zone_id

    def add_level(
        event_ts: int,
        expiry_ts: int,
        level_type: str,
        price: float,
        weight: float,
    ) -> None:
        nonlocal zone_id
        if not np.isfinite(price) or price <= 0:
            return
        events.append(
            ZoneEvent(
                event_ts=event_ts,
                zone_id=zone_id,
                timeframe="prev",
                level_type=level_type,
                lower=float(price),
                upper=float(price),
                expiry_ts=expiry_ts,
                touch_ts=event_ts,
                touch_score=weight,
                tf_weight=1.0,
                default_role="resistance",
                is_new=True,
            )
        )
        zone_id += 1

    if cfg.use_prev_levels:
        days = daily["day"].to_numpy(dtype="int64")
        for idx in range(1, len(daily)):
            day = int(days[idx])
            start = day * DAY_MS
            end = start + DAY_MS
            prev = daily.iloc[idx - 1]
            add_level(start, end, "prev_day_high", float(prev["high"]), cfg.prev_day_weight)
            add_level(start, end, "prev_day_low", float(prev["low"]), cfg.prev_day_weight)
            add_level(start, end, "prev_day_close", float(prev["close"]), cfg.prev_day_weight)
        # Weekly bars (UTC Monday 00:00).
        daily["week"] = (daily["day"] + 3) // 7
        weekly = (
            daily.groupby("week", sort=True)
            .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
            .reset_index()
        )
        weeks = weekly["week"].to_numpy(dtype="int64")
        for idx in range(len(weekly)):
            week = int(weeks[idx])
            start = (week * 7 - 3) * DAY_MS
            end = start + 7 * DAY_MS
            cur = weekly.iloc[idx]
            add_level(start, end, "weekly_open", float(cur["open"]), cfg.open_weight)
            if idx > 0:
                prev = weekly.iloc[idx - 1]
                add_level(start, end, "prev_week_high", float(prev["high"]), cfg.prev_week_weight)
                add_level(start, end, "prev_week_low", float(prev["low"]), cfg.prev_week_weight)
                add_level(start, end, "prev_week_close", float(prev["close"]), cfg.prev_week_weight)
        # Monthly bars (UTC calendar month).
        dt = pd.to_datetime(daily["day"].to_numpy(dtype="int64") * DAY_MS, unit="ms", utc=True)
        daily["month"] = dt.year * 12 + (dt.month - 1)
        monthly = (
            daily.groupby("month", sort=True)
            .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
            .reset_index()
        )
        months = monthly["month"].to_numpy(dtype="int64")
        for idx in range(len(monthly)):
            month = int(months[idx])
            year = month // 12
            mon = month % 12 + 1
            start = int(pd.Timestamp(year=year, month=mon, day=1, tz="UTC").value // 1_000_000)
            if mon == 12:
                end = int(pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC").value // 1_000_000)
            else:
                end = int(pd.Timestamp(year=year, month=mon + 1, day=1, tz="UTC").value // 1_000_000)
            cur = monthly.iloc[idx]
            add_level(start, end, "monthly_open", float(cur["open"]), cfg.open_weight)
            if idx > 0:
                prev = monthly.iloc[idx - 1]
                add_level(start, end, "prev_month_high", float(prev["high"]), cfg.prev_month_weight)
                add_level(start, end, "prev_month_low", float(prev["low"]), cfg.prev_month_weight)
                add_level(start, end, "prev_month_close", float(prev["close"]), cfg.prev_month_weight)
    if cfg.use_session:
        step = cfg.session_hours * 3_600_000
        ts = frame["ts"].to_numpy(dtype="int64")
        bucket = (ts // step) * step
        tmp = pd.DataFrame(
            {
                "bucket": bucket,
                "high": frame["high"].to_numpy(dtype="float64"),
                "low": frame["low"].to_numpy(dtype="float64"),
            }
        )
        sess = tmp.groupby("bucket", sort=True).agg(high=("high", "max"), low=("low", "min")).reset_index()
        buckets = sess["bucket"].to_numpy(dtype="int64")
        for idx in range(1, len(sess)):
            start = int(buckets[idx])
            end = start + step
            prev = sess.iloc[idx - 1]
            add_level(start, end, "prev_session_high", float(prev["high"]), cfg.session_weight)
            add_level(start, end, "prev_session_low", float(prev["low"]), cfg.session_weight)
    return events, zone_id


def build_volume_profile_events(
    frame: pd.DataFrame, *, cfg: SRConfig, next_zone_id: int
) -> tuple[list[ZoneEvent], int]:
    if not cfg.use_volume_profile:
        return [], next_zone_id
    daily = _daily_utc(frame)
    days = daily["day"].to_numpy(dtype="int64")
    ts = frame["ts"].to_numpy(dtype="int64")
    high = frame["high"].to_numpy(dtype="float64")
    low = frame["low"].to_numpy(dtype="float64")
    close = frame["close"].to_numpy(dtype="float64")
    volume = (
        frame["volume"].to_numpy(dtype="float64")
        if "volume" in frame.columns
        else np.ones(len(frame))
    )
    tp = (high + low + close) / 3.0
    bar_day = ts // DAY_MS
    events: list[ZoneEvent] = []
    zone_id = next_zone_id
    lookback_bars = cfg.vp_lookback_days * 96
    for idx in range(cfg.vp_lookback_days, len(daily)):
        day = int(days[idx])
        start = day * DAY_MS
        end = start + DAY_MS
        mask = (bar_day >= day - cfg.vp_lookback_days) & (bar_day < day)
        if int(mask.sum()) < lookback_bars // 2:
            continue
        p = tp[mask]
        v = volume[mask]
        lo = float(p.min())
        hi = float(p.max())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        hist, edges = np.histogram(p, bins=cfg.vp_bins, range=(lo, hi), weights=v)
        total = float(hist.sum())
        if total <= 0:
            continue
        poc_bin = int(np.argmax(hist))
        lower_bin = upper_bin = poc_bin
        covered = float(hist[poc_bin])
        while covered < 0.70 * total and (lower_bin > 0 or upper_bin < len(hist) - 1):
            left_v = float(hist[lower_bin - 1]) if lower_bin > 0 else -1.0
            right_v = float(hist[upper_bin + 1]) if upper_bin < len(hist) - 1 else -1.0
            if left_v >= right_v and lower_bin > 0:
                lower_bin -= 1
                covered += left_v
            elif upper_bin < len(hist) - 1:
                upper_bin += 1
                covered += right_v
            else:
                break
        poc = float(0.5 * (edges[poc_bin] + edges[poc_bin + 1]))
        val = float(edges[lower_bin])
        vah = float(edges[upper_bin + 1])
        for level_type, price, weight in (
            ("vp_poc", poc, cfg.vp_poc_weight),
            ("vp_vah", vah, cfg.vp_va_weight),
            ("vp_val", val, cfg.vp_va_weight),
        ):
            events.append(
                ZoneEvent(
                    event_ts=start,
                    zone_id=zone_id,
                    timeframe="vp",
                    level_type=level_type,
                    lower=price,
                    upper=price,
                    expiry_ts=end,
                    touch_ts=start,
                    touch_score=weight,
                    tf_weight=1.0,
                    default_role="resistance",
                    is_new=True,
                )
            )
            zone_id += 1
    return events, zone_id


def build_avwap_series(
    frame: pd.DataFrame,
    *,
    daily_pivots: list[Pivot],
    weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal anchored VWAP from the most recent confirmed daily pivot.

    Returns (vwap, kind) arrays aligned to the 15m frame; kind is 1 for an
    anchor from a swing low and -1 from a swing high. NaN before any anchor.
    """
    n = len(frame)
    out = np.full(n, np.nan, dtype="float64")
    kind = np.zeros(n, dtype="int8")
    if not daily_pivots or n == 0:
        return out, kind
    ts = frame["ts"].to_numpy(dtype="int64")
    close_ts = ts + EXEC_INTERVAL_MS
    tp = (
        frame["high"].to_numpy(dtype="float64")
        + frame["low"].to_numpy(dtype="float64")
        + frame["close"].to_numpy(dtype="float64")
    ) / 3.0
    vol = (
        frame["volume"].to_numpy(dtype="float64")
        if "volume" in frame.columns
        else np.ones(n, dtype="float64")
    )
    pv = tp * vol
    pivots = sorted(daily_pivots, key=lambda p: p.confirm_ts)
    # For each execution bar, find the latest pivot confirmed by its close.
    confirm = np.array([p.confirm_ts for p in pivots], dtype="int64")
    anchor_ts = np.array([p.ts_close for p in pivots], dtype="int64")
    anchor_kind = np.array([1 if p.kind == "low" else -1 for p in pivots], dtype="int8")
    idx = np.searchsorted(confirm, close_ts, side="right") - 1
    valid = idx >= 0
    if not valid.any():
        return out, kind
    # Segment bars by which pivot is the active anchor.
    boundaries = np.flatnonzero(np.diff(idx) != 0) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n]])
    for s, e in zip(starts, ends):
        p_idx = int(idx[s])
        if p_idx < 0:
            continue
        anchor_start_ts = int(anchor_ts[p_idx])
        a_start = int(np.searchsorted(ts, anchor_start_ts, side="left"))
        if a_start >= e:
            continue
        seg_pv = pv[a_start:e]
        seg_v = vol[a_start:e]
        csum_pv = np.cumsum(seg_pv)
        csum_v = np.cumsum(seg_v)
        # Only fill bars s..e-1; bars between a_start and s correspond to an
        # earlier anchor and must not be overwritten.
        off = s - a_start
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = csum_pv / csum_v
        vals = np.where(csum_v > 0, vals, np.nan)
        out[s:e] = vals[off:]
        kind[s:e] = int(anchor_kind[p_idx])
    return out, kind


def _zone_strength(zone: Zone, close_ts: int, decay_ms: float, mode: str = "sum") -> float:
    contributions: list[float] = []
    for touch_ts, score in zone.touches:
        age = max(0, close_ts - touch_ts)
        decay = math.exp(-age / decay_ms) if decay_ms > 0 else 1.0
        contributions.append(score * decay)
    if not contributions:
        base = 0.0
    elif mode == "max":
        base = max(contributions)
    elif mode == "recency":
        base = max(
            math.exp(-max(0, close_ts - touch_ts) / decay_ms) if decay_ms > 0 else 1.0
            for touch_ts, _ in zone.touches
        )
    elif mode == "sqrt_sum":
        base = math.sqrt(sum(contributions))
    elif mode == "mean":
        base = sum(contributions) / len(contributions)
    else:
        base = sum(contributions)
    return float(base * zone.tf_weight)


def build_sr_features(
    frame: pd.DataFrame,
    *,
    cfg: SRConfig | None = None,
    htf_frames: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Attach causal nearest S/R zone columns to a 15m execution frame.

    ``htf_frames`` may provide pre-resampled UTC frames for ``1H``, ``4H`` and
    ``1D``. When omitted (and ``cfg.use_htf``), they are resampled from the 15m
    frame. Extra level families are all computed from the 15m frame.
    """
    cfg = cfg or SRConfig()
    out = frame.reset_index(drop=True).copy()
    n = len(out)
    if n == 0:
        return out
    ts = out["ts"].to_numpy(dtype="int64")
    close = out["close"].to_numpy(dtype="float64")
    close_ts = ts + EXEC_INTERVAL_MS
    atr_vals = atr(out["high"], out["low"], out["close"], 14).to_numpy(dtype="float64")

    # Resample execution timeframe into UTC-aligned higher timeframes.
    tf_map: dict[str, tuple[pd.DataFrame, int]] = {"15m": (out, EXEC_INTERVAL_MS)}
    if cfg.use_htf:
        provided = htf_frames or {}
        for tf, step in (("1H", 3_600_000), ("4H", 14_400_000), ("1D", DAY_MS)):
            if tf in provided and provided[tf] is not None and len(provided[tf]) > 0:
                tf_map[tf] = (provided[tf].reset_index(drop=True), step)
            else:
                tf_map[tf] = (resample_utc(out, step), step)

    events: list[ZoneEvent] = []
    next_id = 1
    daily_pivots: list[Pivot] = []
    for tf, (tf_frame, step) in tf_map.items():
        if tf != "15m" and not cfg.use_htf:
            continue
        pivots = find_pivots(
            tf_frame, timeframe=tf, interval_ms=step, left=cfg.left, right=cfg.right
        )
        if tf == "1D":
            daily_pivots = pivots
        ev, next_id = build_swing_events(
            pivots, cfg=cfg, interval_ms=step, next_zone_id=next_id
        )
        events.extend(ev)
    time_events, next_id = build_time_level_events(out, cfg=cfg, next_zone_id=next_id)
    events.extend(time_events)
    vp_events, next_id = build_volume_profile_events(out, cfg=cfg, next_zone_id=next_id)
    events.extend(vp_events)

    avwap = np.full(n, np.nan, dtype="float64")
    avwap_kind = np.zeros(n, dtype="int8")
    if cfg.use_avwap:
        avwap, avwap_kind = build_avwap_series(
            out, daily_pivots=daily_pivots, weight=cfg.avwap_weight
        )

    events.sort(key=lambda e: (e.event_ts, e.zone_id))

    zones: dict[int, Zone] = {}
    centers: list[tuple[float, int]] = []
    expiry_heap: list[tuple[int, int]] = []
    ev_idx = 0
    n_events = len(events)

    def remove_center(zone: Zone) -> None:
        key = (zone.center, zone.zone_id)
        pos = bisect.bisect_left(centers, key)
        if pos < len(centers) and centers[pos] == key:
            centers.pop(pos)
        else:
            # Floating point fallback: scan nearby for the id.
            for k in range(max(0, pos - 2), min(len(centers), pos + 3)):
                if centers[k][1] == zone.zone_id:
                    centers.pop(k)
                    break

    def add_center(zone: Zone) -> None:
        bisect.insort(centers, (zone.center, zone.zone_id))

    # Output columns for the nearest support/resistance zones.
    n_levels = int(cfg.n_levels)
    columns: dict[str, np.ndarray] = {}
    for side in ("sup", "res"):
        for k in range(n_levels):
            columns[f"{side}{k}_upper"] = np.full(n, np.nan, dtype="float64")
            columns[f"{side}{k}_lower"] = np.full(n, np.nan, dtype="float64")
            columns[f"{side}{k}_strength"] = np.full(n, np.nan, dtype="float64")
            columns[f"{side}{k}_type"] = np.full(n, "", dtype=object)
            columns[f"{side}{k}_id"] = np.full(n, -1, dtype="int64")

    # Process every execution bar in order.
    for i in range(n):
        now_close = int(close_ts[i])
        px = float(close[i])
        atr_i = float(atr_vals[i]) if np.isfinite(atr_vals[i]) and atr_vals[i] > 0 else px * 0.002

        # (1) Add/update zones confirmed at or before this bar's close.
        while ev_idx < n_events and events[ev_idx].event_ts <= now_close:
            ev = events[ev_idx]
            ev_idx += 1
            existing = zones.get(ev.zone_id)
            if existing is not None and existing.active:
                remove_center(existing)
                existing.lower = ev.lower
                existing.upper = ev.upper
                existing.touches.append((ev.touch_ts, ev.touch_score))
                existing.level_type = ev.level_type
                add_center(existing)
            elif existing is None:
                if px >= ev.upper:
                    role = "support"
                elif px <= ev.lower:
                    role = "resistance"
                else:
                    role = ev.default_role
                zone = Zone(
                    zone_id=ev.zone_id,
                    timeframe=ev.timeframe,
                    level_type=ev.level_type,
                    lower=ev.lower,
                    upper=ev.upper,
                    created_ts=ev.event_ts,
                    expiry_ts=ev.expiry_ts,
                    touches=[(ev.touch_ts, ev.touch_score)],
                    role=role,
                    tf_weight=ev.tf_weight,
                )
                zones[ev.zone_id] = zone
                add_center(zone)
                heapq.heappush(expiry_heap, (ev.expiry_ts, ev.zone_id))

        # (2) Expire old zones.
        while expiry_heap and expiry_heap[0][0] <= now_close:
            _, zid = heapq.heappop(expiry_heap)
            zone = zones.get(zid)
            if zone is not None and zone.active and zone.expiry_ts <= now_close:
                zone.active = False
                remove_center(zone)

        # (3) Lifecycle role flips on closes through a zone by the buffer.
        prev_px = float(close[i - 1]) if i > 0 else px
        buf = cfg.flip_buffer_atr * atr_i
        search_pad = (cfg.tol_atr + cfg.zone_pad_atr + cfg.flip_buffer_atr + 1.0) * atr_i
        lo_search = min(prev_px, px) - search_pad
        hi_search = max(prev_px, px) + search_pad
        left_pos = bisect.bisect_left(centers, (lo_search, -10**18))
        right_pos = bisect.bisect_right(centers, (hi_search, 10**18))
        to_remove: list[int] = []
        for pos in range(left_pos, right_pos):
            zone = zones[centers[pos][1]]
            if not zone.active:
                continue
            if zone.role == "support" and px < zone.lower - buf:
                zone.role = "resistance"
                zone.flips += 1
            elif zone.role == "resistance" and px > zone.upper + buf:
                zone.role = "support"
                zone.flips += 1
            if zone.flips > cfg.max_flips:
                zone.active = False
                to_remove.append(zone.zone_id)
        for zid in to_remove:
            zone = zones[zid]
            remove_center(zone)

        # (4) Query nearest support/resistance zones on each side.
        decay_ms = cfg.decay_bars * EXEC_INTERVAL_MS
        support_candidates: list[dict] = []
        pos = bisect.bisect_right(centers, (px, 10**18))
        idx = pos - 1
        while idx >= 0 and len(support_candidates) < n_levels + 2:
            zone = zones[centers[idx][1]]
            idx -= 1
            if not zone.active or zone.role != "support":
                continue
            support_candidates.append(
                {
                    "upper": zone.upper,
                    "lower": zone.lower,
                    "strength": _zone_strength(zone, now_close, decay_ms, cfg.strength_mode),
                    "type": zone.level_type,
                    "id": zone.zone_id,
                    "distance": max(0.0, px - zone.upper),
                }
            )
        resistance_candidates: list[dict] = []
        pos = bisect.bisect_left(centers, (px, -10**18))
        idx = pos
        while idx < len(centers) and len(resistance_candidates) < n_levels + 2:
            zone = zones[centers[idx][1]]
            idx += 1
            if not zone.active or zone.role != "resistance":
                continue
            resistance_candidates.append(
                {
                    "upper": zone.upper,
                    "lower": zone.lower,
                    "strength": _zone_strength(zone, now_close, decay_ms, cfg.strength_mode),
                    "type": zone.level_type,
                    "id": zone.zone_id,
                    "distance": max(0.0, zone.lower - px),
                }
            )

        # Synthetic level families merged into the same nearest list.
        if cfg.use_round:
            for step in cfg.round_steps:
                if step <= 0:
                    continue
                below = math.floor(px / step) * step
                above = math.ceil(px / step) * step
                if below > 0:
                    support_candidates.append(
                        {
                            "upper": below,
                            "lower": below,
                            "strength": cfg.round_weight,
                            "type": f"round_{int(step)}",
                            "id": -int(step) - 1000000,
                            "distance": max(0.0, px - below),
                        }
                    )
                if above > 0:
                    resistance_candidates.append(
                        {
                            "upper": above,
                            "lower": above,
                            "strength": cfg.round_weight,
                            "type": f"round_{int(step)}",
                            "id": -int(step) - 2000000,
                            "distance": max(0.0, above - px),
                        }
                    )
        if cfg.use_avwap and np.isfinite(avwap[i]):
            level = float(avwap[i])
            if level <= px:
                support_candidates.append(
                    {
                        "upper": level,
                        "lower": level,
                        "strength": cfg.avwap_weight,
                        "type": "avwap",
                        "id": -3000001,
                        "distance": px - level,
                    }
                )
            else:
                resistance_candidates.append(
                    {
                        "upper": level,
                        "lower": level,
                        "strength": cfg.avwap_weight,
                        "type": "avwap",
                        "id": -3000002,
                        "distance": level - px,
                    }
                )

        support_candidates.sort(key=lambda c: c["distance"])
        resistance_candidates.sort(key=lambda c: c["distance"])
        for k in range(n_levels):
            if k < len(support_candidates):
                c = support_candidates[k]
                columns[f"sup{k}_upper"][i] = c["upper"]
                columns[f"sup{k}_lower"][i] = c["lower"]
                columns[f"sup{k}_strength"][i] = c["strength"]
                columns[f"sup{k}_type"][i] = c["type"]
                columns[f"sup{k}_id"][i] = c["id"]
            if k < len(resistance_candidates):
                c = resistance_candidates[k]
                columns[f"res{k}_upper"][i] = c["upper"]
                columns[f"res{k}_lower"][i] = c["lower"]
                columns[f"res{k}_strength"][i] = c["strength"]
                columns[f"res{k}_type"][i] = c["type"]
                columns[f"res{k}_id"][i] = c["id"]

    for name, values in columns.items():
        out[name] = values
    return out


def build_context_features(
    frame: pd.DataFrame,
    *,
    htf_frames: dict[str, pd.DataFrame] | None = None,
    adx_n: int = 14,
    ema_bars: int = 20,
    slope_bars: int = 3,
) -> pd.DataFrame:
    """Attach causal regime/context columns to the 15m frame."""
    out = frame.reset_index(drop=True).copy()
    n = len(out)
    if n == 0:
        return out
    ts = out["ts"].to_numpy(dtype="int64")
    close_ts = ts + EXEC_INTERVAL_MS
    high = out["high"].astype("float64")
    low = out["low"].astype("float64")
    close = out["close"].astype("float64")
    atr_s = atr(high, low, close, 14)
    atr_pct = (atr_s / close).astype("float64")
    adx_s, plus_di, minus_di = adx(high, low, close, period=adx_n)
    out["atr14"] = atr_s.to_numpy(dtype="float64")
    out["atr_pct"] = atr_pct.to_numpy(dtype="float64")
    out["adx14"] = adx_s.to_numpy(dtype="float64")
    out["plus_di"] = plus_di.to_numpy(dtype="float64")
    out["minus_di"] = minus_di.to_numpy(dtype="float64")
    mid, upper, lower, width = (
        sma(close, 20),
        sma(close, 20) + 2.0 * close.rolling(20, min_periods=20).std(ddof=0),
        sma(close, 20) - 2.0 * close.rolling(20, min_periods=20).std(ddof=0),
        None,
    )
    width = (upper - lower) / mid
    out["bb_width"] = width.to_numpy(dtype="float64")
    if "volume" in out.columns:
        vol = out["volume"].astype("float64")
        out["volume_ratio"] = (vol / vol.rolling(20, min_periods=5).mean()).fillna(1.0).to_numpy()
    else:
        out["volume_ratio"] = np.ones(n, dtype="float64")
    # Rolling ATR percentile thresholds (trailing 30 days).
    win = 30 * 96
    q30 = atr_pct.rolling(win, min_periods=288).quantile(0.30)
    q70 = atr_pct.rolling(win, min_periods=288).quantile(0.70)
    vol_regime = np.where(
        atr_pct <= q30, "low", np.where(atr_pct >= q70, "high", "normal")
    )
    out["vol_regime"] = vol_regime

    provided = htf_frames or {}
    bias_cols: dict[str, np.ndarray] = {}
    slope_cols: dict[str, np.ndarray] = {}
    for tf, step in (("1H", 3_600_000), ("4H", 14_400_000)):
        htf = provided.get(tf)
        if htf is None:
            htf = resample_utc(out, step)
        htf = htf.sort_values("ts").reset_index(drop=True)
        htf_close = htf["close"].astype("float64")
        htf_ema = ema(htf_close, ema_bars)
        slope = (htf_ema.diff(slope_bars) / htf_close).astype("float64")
        right = pd.DataFrame(
            {
                "close_ts": htf["ts"].astype("int64") + step,
                "slope": slope.to_numpy(dtype="float64"),
                "above": (htf_close > htf_ema).to_numpy(dtype=bool),
            }
        )
        left = pd.DataFrame({"__pos": np.arange(n), "close_ts": close_ts})
        merged = pd.merge_asof(
            left.sort_values("close_ts"),
            right.sort_values("close_ts"),
            on="close_ts",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values("__pos")
        slope_arr = merged["slope"].to_numpy(dtype="float64")
        above_arr = merged["above"].fillna(False).to_numpy(dtype=bool)
        bias = np.where(
            (slope_arr > 0) & above_arr,
            "bull",
            np.where((slope_arr < 0) & (~above_arr), "bear", "neutral"),
        )
        bias_cols[tf] = bias
        slope_cols[tf] = slope_arr
        out[f"htf_{tf}_bias"] = bias
        out[f"htf_{tf}_slope"] = slope_arr
    bias_1h = bias_cols.get("1H", np.full(n, "neutral", dtype=object))
    adx_arr = adx_s.to_numpy(dtype="float64")
    out["regime"] = np.where(
        (adx_arr >= 20.0) & (bias_1h == "bull"),
        "trend_bull",
        np.where((adx_arr >= 20.0) & (bias_1h == "bear"), "trend_bear", "range"),
    )
    return out
