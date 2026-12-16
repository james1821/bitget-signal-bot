"""Trade records and chart data for the interactive trade viewer.

Everything here is derived from the exact trade rows produced by the backtest
engine and the exact OHLCV frame that engine saw. Nothing is recomputed from
approximate levels: the initial stop/target and the recorded stop/target paths
come straight from the engine's trade records.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from bot.data.intervals import interval_ms


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _val(row: Any, key: str, default: Any = None) -> Any:
    try:
        value = row.get(key, default)
    except AttributeError:
        try:
            value = row[key]
        except (KeyError, IndexError, TypeError):
            return default
    return default if _is_nan(value) else value


def _float(row: Any, key: str, default: float = 0.0) -> float:
    value = _val(row, key, default)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return default if not math.isfinite(out) else out


def _int(row: Any, key: str, default: int = 0) -> int:
    value = _val(row, key, default)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _bool(row: Any, key: str) -> bool:
    value = _val(row, key, False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain JSON-safe Python values."""
    if value is None or _is_nan(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return value
    return value


def _iso(ts_ms: int) -> str:
    return pd.to_datetime(ts_ms, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M UTC")


def parse_levels(raw: Any) -> list[list[Any]]:
    """Parse a JSON-encoded level path; legacy reports may not have one."""
    if raw is None or _is_nan(raw):
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() == "nan":
            return []
        try:
            raw = json.loads(text)
        except (ValueError, TypeError):
            return []
    if not isinstance(raw, list):
        return []
    return [list(item) for item in raw if isinstance(item, (list, tuple)) and len(item) >= 2]


def _stop_path(raw: Any) -> list[dict[str, Any]]:
    """Coalesce repeated timestamps to the level actually used that bar."""
    out: list[dict[str, Any]] = []
    for item in parse_levels(raw):
        try:
            ts = int(float(item[0]))
            price = float(item[1])
        except (TypeError, ValueError):
            continue
        reason = str(item[2]) if len(item) > 2 else ""
        if out and out[-1]["ts"] == ts:
            out[-1] = {"ts": ts, "price": price, "reason": reason}
        else:
            out.append({"ts": ts, "price": price, "reason": reason})
    return out


def _target_path(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in parse_levels(raw):
        try:
            ts = int(float(item[0]))
            price = float(item[1])
        except (TypeError, ValueError):
            continue
        if out and out[-1]["ts"] == ts:
            out[-1] = {"ts": ts, "price": price}
        else:
            out.append({"ts": ts, "price": price})
    return out


def _params_text(params: Any) -> str:
    if isinstance(params, dict):
        return ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
    return "" if params is None else str(params)


def _sizing(
    row: Any,
    *,
    equity_before: float | None,
    risk_pct: float,
) -> dict[str, Any]:
    entry_price = _float(row, "entry_price")
    stop_price = _float(row, "stop_price")
    stop_distance = abs(entry_price - stop_price)
    if equity_before is not None:
        risk_amount = equity_before * risk_pct
        position_size = risk_amount / stop_distance if stop_distance > 0 else 0.0
        return {
            "equity_before": equity_before,
            "risk_amount": risk_amount,
            "position_size": position_size,
            "position_notional": position_size * entry_price,
            "normalized_sizing": False,
        }
    # Validation reports store R-multiples, not account equity. Express size per
    # 1R so the numbers remain meaningful without inventing an account balance.
    return {
        "equity_before": None,
        "risk_amount": 1.0,
        "position_size": 1.0 / stop_distance if stop_distance > 0 else 0.0,
        "position_notional": entry_price / stop_distance if stop_distance > 0 else 0.0,
        "normalized_sizing": True,
    }


def trade_record(
    row: Any,
    index: int,
    *,
    market: str,
    symbol: str,
    timeframe: str,
    strategy: str,
    params: Any = None,
    equity_before: float | None = None,
    risk_pct: float = 0.01,
) -> dict[str, Any]:
    """Convert one engine trade row into a JSON-safe browser record."""
    side = _int(row, "side", 1)
    entry_ts = _int(row, "entry_ts")
    exit_ts = _int(row, "exit_ts")
    entry_price = _float(row, "entry_price")
    exit_price = _float(row, "exit_price")
    stop_price = _float(row, "stop_price")
    raw_target = _val(row, "target_price", None)
    has_fixed_target = False
    target_price: float | None = None
    if raw_target is not None and not _is_nan(raw_target):
        try:
            candidate_target = float(raw_target)
        except (TypeError, ValueError):
            candidate_target = float("nan")
        if math.isfinite(candidate_target):
            has_fixed_target = True
            target_price = candidate_target
    r_multiple = _float(row, "r_multiple")
    bars_held = _float(row, "bars_held")
    try:
        hold_hours = bars_held * interval_ms(timeframe) / 3_600_000.0
    except Exception:
        hold_hours = 0.0
    sizing = _sizing(row, equity_before=equity_before, risk_pct=risk_pct)
    risk_amount = sizing["risk_amount"]

    fees_r = _float(row, "fees_r", float("nan")) if _val(row, "fees_r") is not None else None
    funding_r = (
        _float(row, "funding_r", float("nan")) if _val(row, "funding_r") is not None else None
    )
    slippage_r = (
        _float(row, "slippage_r", float("nan")) if _val(row, "slippage_r") is not None else None
    )
    if fees_r is not None and not math.isfinite(fees_r):
        fees_r = None
    if funding_r is not None and not math.isfinite(funding_r):
        funding_r = None
    if slippage_r is not None and not math.isfinite(slippage_r):
        slippage_r = None

    stop_path = _stop_path(_val(row, "stop_path"))
    target_path = _target_path(_val(row, "target_path"))
    final_stop = stop_path[-1]["price"] if stop_path else stop_price
    trailing_used = bool(stop_path) and (
        abs(final_stop - stop_price) > 1e-12
        or any(point.get("reason") == "trail" for point in stop_path)
    )
    exit_reason = str(_val(row, "exit_reason", "") or "")
    record: dict[str, Any] = {
        "index": int(index),
        "market": market,
        "symbol": symbol,
        "timeframe": timeframe,
        "strategy": strategy,
        "params": params if isinstance(params, dict) else _params_text(params),
        "params_text": _params_text(params),
        "side": side,
        "direction": "LONG" if side > 0 else "SHORT",
        "entry_ts": entry_ts,
        "exit_ts": exit_ts,
        "entry_time": _iso(entry_ts),
        "exit_time": _iso(exit_ts),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "initial_stop": stop_price,
        "initial_target": target_price,
        "has_fixed_target": has_fixed_target,
        "final_stop": final_stop,
        "risk_per_unit": _float(row, "risk_per_unit"),
        "bars_held": bars_held,
        "holding_hours": hold_hours,
        "exit_reason": exit_reason,
        "gross_r": _float(row, "gross_r"),
        "r_multiple": r_multiple,
        "return_pct": _float(row, "return_pct"),
        "is_win": r_multiple > 0,
        "is_loss": r_multiple < 0,
        "realized_pnl": r_multiple * risk_amount,
        "risk_amount": risk_amount,
        "equity_before": sizing["equity_before"],
        "position_size": sizing["position_size"],
        "position_notional": sizing["position_notional"],
        "normalized_sizing": sizing["normalized_sizing"],
        "fees_r": fees_r,
        "funding_r": funding_r,
        "slippage_r": slippage_r,
        "fees_amount": None if fees_r is None else fees_r * risk_amount,
        "funding_amount": None if funding_r is None else funding_r * risk_amount,
        "slippage_amount": None if slippage_r is None else slippage_r * risk_amount,
        "has_stop_path": bool(stop_path),
        "has_target_path": bool(target_path),
        "trailing_used": trailing_used,
        "stop_changes": max(0, len(stop_path) - 1),
        "target_changes": max(0, len(target_path) - 1),
        "exit_gap": _bool(row, "exit_gap"),
        "both_levels_touched": _bool(row, "both_levels_touched"),
        "fold": _scalar(_val(row, "fold")),
        "regime": _scalar(_val(row, "regime")),
    }
    return record


def build_trade_records(
    trades: pd.DataFrame,
    *,
    market: str,
    symbol: str,
    timeframe: str,
    strategy: str,
    params: Any = None,
    equity: float | None = None,
    risk_pct: float = 0.01,
) -> list[dict[str, Any]]:
    """Build browser records for every trade, preserving performance-metric R."""
    if trades is None or trades.empty:
        return []
    records: list[dict[str, Any]] = []
    equity_before = float(equity) if equity is not None else None
    for position, (_, row) in enumerate(trades.iterrows()):
        record = trade_record(
            row,
            position,
            market=market,
            symbol=symbol,
            timeframe=timeframe,
            strategy=strategy,
            params=params,
            equity_before=equity_before,
            risk_pct=risk_pct,
        )
        records.append(record)
        if equity_before is not None:
            r = float(record["r_multiple"])
            equity_before = max(0.0, equity_before * (1.0 + r * risk_pct))
    return records


def _find_index(ts_values: np.ndarray, target: int) -> int:
    matches = np.flatnonzero(ts_values == target)
    if matches.size:
        return int(matches[0])
    pos = int(np.searchsorted(ts_values, target))
    if pos <= 0:
        return 0
    if pos >= len(ts_values):
        return len(ts_values) - 1
    left = int(ts_values[pos - 1])
    right = int(ts_values[pos])
    return pos - 1 if abs(target - left) <= abs(right - target) else pos


def _series_values(series: pd.Series, start: int, end: int) -> list[float | None]:
    values = series.iloc[start:end].to_numpy(dtype="float64")
    return [float(v) if math.isfinite(float(v)) else None for v in values]


def _bool_values(series: pd.Series, start: int, end: int) -> list[bool]:
    return [bool(v) for v in series.iloc[start:end].to_numpy(dtype=bool)]


def _param_int(record: dict[str, Any], key: str, default: int) -> int:
    params = record.get("params")
    if isinstance(params, dict):
        try:
            return int(params.get(key, default))
        except (TypeError, ValueError):
            return default
    text = str(params or "")
    for part in text.split(","):
        if "=" in part:
            name, _, value = part.partition("=")
            if name.strip() == key:
                try:
                    return int(float(value.strip()))
                except ValueError:
                    return default
    return default


def _fifteen_min_overlays(
    index_frame: pd.DataFrame,
    record: dict[str, Any],
    *,
    start: int,
    end: int,
    signal_index: int,
    entry_idx: int,
) -> dict[str, Any]:
    """Indicator overlays computed from the exact candles the engine saw.

    These are deterministic, causal indicator values (same functions the
    strategy uses), not recalculated trade levels. The entry/exit levels still
    come only from the recorded trade row.
    """
    from bot.features.bxtrender import PROVENANCE_NOTE
    from bot.strategies.fifteen_min import compute_indicators

    ind = compute_indicators(index_frame)
    window_start = start
    window_end = end
    bx = ind.bx
    side = 1 if int(record.get("side", 1)) > 0 else -1
    window = max(1, _param_int(record, "pullback_window", 8))
    if side > 0:
        candidates = (ind.bull_align & ind.touch_long).to_numpy(dtype=bool)
    else:
        candidates = (ind.bear_align & ind.touch_short).to_numpy(dtype=bool)
    pullback_abs: int | None = None
    lo = max(0, entry_idx - window)
    for i in range(min(entry_idx, len(index_frame) - 1), lo - 1, -1):
        if candidates[i]:
            pullback_abs = i
            break
    pullback_index = (
        pullback_abs - window_start
        if pullback_abs is not None and window_start <= pullback_abs < window_end
        else None
    )
    signal_abs = max(0, entry_idx - 1)
    conditions: dict[str, bool] = {}
    if 0 <= signal_abs < len(index_frame):
        conditions = {
            "bull_align": bool(ind.bull_align.iloc[signal_abs]),
            "bear_align": bool(ind.bear_align.iloc[signal_abs]),
            "bx_bull_signal": bool(bx.bull_signal.iloc[signal_abs]),
            "bx_bear_signal": bool(bx.bear_signal.iloc[signal_abs]),
            "trend_green": bool(bx.trend_green.iloc[signal_abs]),
            "trend_red": bool(bx.trend_red.iloc[signal_abs]),
            "close_above_ema200": bool(
                float(index_frame["close"].iloc[signal_abs])
                > float(ind.ema_slow.iloc[signal_abs])
            ),
            "close_below_ema21": bool(
                float(index_frame["close"].iloc[signal_abs])
                < float(ind.ema_fast.iloc[signal_abs])
            ),
        }
    return {
        "kind": "15_min_trade",
        "indicator_label": bx.label,
        "provenance": PROVENANCE_NOTE,
        "ema_fast": _series_values(ind.ema_fast, window_start, window_end),
        "ema_mid": _series_values(ind.ema_mid, window_start, window_end),
        "ema_slow": _series_values(ind.ema_slow, window_start, window_end),
        "bx": {
            "short": _series_values(bx.short_term, window_start, window_end),
            "trend": _series_values(bx.trend, window_start, window_end),
            "signal": _series_values(bx.signal, window_start, window_end),
            "bull_signal": _bool_values(bx.bull_signal, window_start, window_end),
            "bear_signal": _bool_values(bx.bear_signal, window_start, window_end),
            "trend_green": _bool_values(bx.trend_green, window_start, window_end),
            "trend_red": _bool_values(bx.trend_red, window_start, window_end),
        },
        "pullback_index": pullback_index,
        "pullback_side": "long" if side > 0 else "short",
        "confirmation_index": max(0, entry_idx - 1 - window_start),
        "entry_conditions": conditions,
    }


def _bucket_frame(frame: pd.DataFrame, target_bars: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Aggregate a long candle series down to roughly ``target_bars`` bars.

    Returns the aggregated frame plus, for every source candle, the position of
    the aggregated bar it was folded into. Aggregation is OHLC-correct (first
    open, max high, min low, last close, summed volume), so no high or low is
    ever dropped and the last bar's close is still the true last close.
    """
    n = len(frame)
    if target_bars <= 0 or n <= target_bars:
        return frame.reset_index(drop=True), np.arange(n, dtype="int64")
    size = math.ceil(n / target_bars)
    bucket = (np.arange(n) // size).astype("int64")
    grouped = frame.groupby(bucket, sort=True)
    agg = grouped.agg(
        ts=("ts", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    if "volume" in frame.columns:
        agg["volume"] = grouped["volume"].sum()
    else:
        agg["volume"] = 0.0
    # Buckets are sorted and dense over range(n // size + 1), so the bucket id
    # is already the aggregated bar position.
    return agg.reset_index(drop=True), bucket


def _marker(
    record: dict[str, Any],
    *,
    ts_to_pos: dict[int, int],
    fallback: int,
) -> dict[str, Any]:
    """Place one trade's entry/exit onto the aggregated timeline."""
    entry_ts = int(record.get("entry_ts") or 0)
    exit_ts = int(record.get("exit_ts") or 0)
    return {
        "index": int(record.get("index", 0)),
        "side": int(record.get("side", 1)),
        "direction": record.get("direction", "LONG"),
        "entry_ts": entry_ts,
        "exit_ts": exit_ts,
        "entry_time": record.get("entry_time", ""),
        "exit_time": record.get("exit_time", ""),
        "entry_price": record.get("entry_price"),
        "exit_price": record.get("exit_price"),
        "initial_stop": record.get("initial_stop"),
        "initial_target": record.get("initial_target"),
        "has_fixed_target": record.get("has_fixed_target", False),
        "r_multiple": record.get("r_multiple"),
        "is_win": bool(record.get("is_win", False)),
        "exit_reason": record.get("exit_reason", ""),
        "entry_index": ts_to_pos.get(entry_ts, fallback),
        "exit_index": ts_to_pos.get(exit_ts, fallback),
    }


def build_timeline_payload(
    records: list[dict[str, Any]],
    frame: pd.DataFrame,
    *,
    market: str,
    symbol: str,
    timeframe: str,
    target_bars: int = 600,
) -> dict[str, Any]:
    """One continuous candle series spanning every trade, with all trades marked.

    Unlike :func:`build_chart_payload`, which zooms into a single trade with a
    fixed number of context bars, this covers the whole traded range and
    downsamples the candles to stay readable. Entry/exit positions are mapped
    back onto the aggregated bars, and levels stay exactly as the engine
    recorded them.
    """
    if frame is None or frame.empty:
        raise ValueError("no price frame available for this timeline")
    if not records:
        raise ValueError("no trades to plot on this timeline")
    index_frame = frame.reset_index(drop=True)
    ts_values = index_frame["ts"].to_numpy(dtype="int64")

    entry_ts_all = [int(r["entry_ts"]) for r in records if r.get("entry_ts")]
    exit_ts_all = [int(r["exit_ts"]) for r in records if r.get("exit_ts")]
    if not entry_ts_all or not exit_ts_all:
        raise ValueError("trades have no entry/exit timestamps")
    start_abs = _find_index(ts_values, min(entry_ts_all))
    end_abs = _find_index(ts_values, max(exit_ts_all))
    if end_abs < start_abs:
        start_abs, end_abs = end_abs, start_abs
    window_full = index_frame.iloc[start_abs : end_abs + 1]
    if window_full.empty:
        raise ValueError("no candles inside the traded range")

    bars, bucket_of = _bucket_frame(window_full, max(1, int(target_bars)))
    ts_to_pos = {
        int(ts): int(bucket_of[pos])
        for pos, ts in enumerate(ts_values[start_abs : end_abs + 1])
    }
    last_pos = max(0, len(bars) - 1)
    candles = [
        {
            "ts": int(row_data.ts),
            "time": _iso(int(row_data.ts)),
            "open": float(row_data.open),
            "high": float(row_data.high),
            "low": float(row_data.low),
            "close": float(row_data.close),
            "volume": float(getattr(row_data, "volume", 0.0) or 0.0),
        }
        for row_data in bars.itertuples(index=False)
    ]
    markers = [
        _marker(record, ts_to_pos=ts_to_pos, fallback=last_pos)
        for record in sorted(records, key=lambda r: int(r.get("entry_ts") or 0))
    ]
    for marker in markers:
        if marker["exit_index"] < marker["entry_index"]:
            marker["exit_index"] = marker["entry_index"]

    wins = sum(1 for m in markers if m["is_win"])
    r_values = [
        float(m["r_multiple"]) for m in markers if m.get("r_multiple") is not None
    ]
    return {
        "market": market,
        "symbol": symbol,
        "timeframe": timeframe,
        "candles": candles,
        "trades": markers,
        "bar_count": len(candles),
        "source_bars": len(window_full),
        "downsampled": len(candles) != len(window_full),
        "window_start_ts": int(window_full["ts"].iloc[0]),
        "window_end_ts": int(window_full["ts"].iloc[-1]),
        "trade_count": len(markers),
        "wins": wins,
        "losses": len(markers) - wins,
        "total_r": sum(r_values) if r_values else 0.0,
    }


def build_chart_payload(
    record: dict[str, Any],
    row: Any,
    frame: pd.DataFrame,
    *,
    context_bars: int = 20,
) -> dict[str, Any]:
    """Return the actual candles around a trade plus its recorded levels."""
    if frame is None or frame.empty:
        raise ValueError("no price frame available for this trade")
    context = max(0, min(int(context_bars), 200))
    index_frame = frame.reset_index(drop=True)
    ts_values = index_frame["ts"].to_numpy(dtype="int64")
    entry_ts = int(record["entry_ts"])
    exit_ts = int(record["exit_ts"])
    entry_idx = _find_index(ts_values, entry_ts)
    exit_idx = _find_index(ts_values, exit_ts)
    if exit_idx < entry_idx:
        entry_idx, exit_idx = exit_idx, entry_idx
    start = max(0, entry_idx - context)
    end = min(len(index_frame), exit_idx + context + 1)
    window = index_frame.iloc[start:end]

    candles = [
        {
            "ts": int(row_data.ts),
            "time": _iso(int(row_data.ts)),
            "open": float(row_data.open),
            "high": float(row_data.high),
            "low": float(row_data.low),
            "close": float(row_data.close),
            "volume": float(getattr(row_data, "volume", 0.0) or 0.0),
        }
        for row_data in window.itertuples(index=False)
    ]

    stop_path = _stop_path(_val(row, "stop_path"))
    target_path = _target_path(_val(row, "target_path"))
    enriched = dict(record)
    enriched["stop_path"] = stop_path
    enriched["target_path"] = target_path
    payload: dict[str, Any] = {
        "trade": enriched,
        "candles": candles,
        "entry_index": entry_idx - start,
        "exit_index": exit_idx - start,
        "signal_index": max(0, entry_idx - start - 1),
        "context_bars": context,
        "window_start_ts": int(window["ts"].iloc[0]),
        "window_end_ts": int(window["ts"].iloc[-1]),
    }
    if str(record.get("strategy", "")) in {"15_min_trade", "15 Min Trade"}:
        payload["overlays"] = _fifteen_min_overlays(
            index_frame,
            record,
            start=start,
            end=end,
            signal_index=payload["signal_index"],
            entry_idx=entry_idx,
        )
    return payload
