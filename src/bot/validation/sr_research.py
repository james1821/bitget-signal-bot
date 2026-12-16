"""Research utilities for the 15m support/resistance strategy.

Covers data preparation (8h funding attached to the bar that closes at the
settlement timestamp), fixed-parameter walk-forward evaluation, cost stress,
Monte Carlo bootstrap and statistical summary helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.features.sr_levels import SRConfig, build_context_features, build_sr_features
from bot.strategies.base import Candidate, RiskParams, Strategy

DAY_MS = 86_400_000
EXEC_INTERVAL_MS = 900_000
HOLDOUT_DAYS = 182


def load_funding(path: Path) -> pd.DataFrame:
    funding = pd.read_parquet(path)
    return funding[["funding_ts", "funding_rate"]].sort_values("funding_ts").reset_index(drop=True)


def attach_funding(frame: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Attach the 8h funding rate to the 15m bar that closes at settlement."""
    out = frame.copy()
    bar_ts = funding["funding_ts"].to_numpy(dtype="int64") - EXEC_INTERVAL_MS
    rates = funding["funding_rate"].to_numpy(dtype="float64")
    series = pd.Series(rates, index=bar_ts)
    series = series[~series.index.duplicated(keep="last")]
    out["funding_rate"] = out["ts"].map(series).fillna(0.0).astype("float64")
    return out


def split_dev_holdout(frame: pd.DataFrame, holdout_days: int = HOLDOUT_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    end_ts = int(frame["ts"].max())
    holdout_start = end_ts - holdout_days * DAY_MS
    dev = frame[frame["ts"] < holdout_start].reset_index(drop=True)
    holdout = frame[frame["ts"] >= holdout_start].reset_index(drop=True)
    return dev, holdout


def build_feature_frame(frame: pd.DataFrame, cfg: SRConfig) -> pd.DataFrame:
    sr = build_sr_features(frame, cfg=cfg)
    return build_context_features(sr)


def scale_costs(costs: Costs, factor: float) -> Costs:
    return replace(
        costs,
        taker_fee_bps=costs.taker_fee_bps * factor,
        maker_fee_bps=costs.maker_fee_bps * factor,
        slippage_bps=costs.slippage_bps * factor,
        slippage_atr_frac=costs.slippage_atr_frac * factor,
        slippage_range_frac=costs.slippage_range_frac * factor,
    )


@dataclass(slots=True)
class FoldSummary:
    fold: int
    test_start_ts: int
    test_end_ts: int
    trades: int
    net_r: float
    avg_r: float
    win_rate: float


@dataclass(slots=True)
class WalkForwardOutput:
    trades: pd.DataFrame
    folds: list[FoldSummary]
    counters: dict[str, int]


def params_string(strategy: Strategy, risk: RiskParams) -> str:
    items = [f"{k}={v}" for k, v in sorted(strategy.params.items())]
    items.extend(
        [
            f"max_cost_r={risk.max_cost_r:g}",
            f"stop_floor_atr={risk.stop_floor_atr:g}",
            f"limit={int(risk.limit_entry)}",
            f"cooldown={risk.cooldown_bars}",
            f"max_trades_day={risk.max_trades_per_day}",
            f"partial_r={risk.partial_exit_r:g}",
            f"trail_atr={risk.trail_atr:g}",
            f"session={','.join(str(h) for h in risk.session_hours)}",
        ]
    )
    return ";".join(items)


def run_window(
    frame: pd.DataFrame,
    strategy: Strategy,
    risk: RiskParams,
    *,
    costs: Costs,
    interval_ms: int = EXEC_INTERVAL_MS,
    perp: bool = True,
    warmup: int = 300,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run one backtest over a frame (optionally clipping trades to a time range)."""
    if len(frame) <= 30:
        return pd.DataFrame(), {}
    signals = strategy.generate_signals(frame, risk=risk)
    if start_ts is not None:
        # Suppress entries during the warm-up portion of the slice so a
        # pre-test position cannot block entries at the start of the window.
        ts_values = frame["ts"].to_numpy(dtype="int64")
        pre = np.flatnonzero(ts_values < start_ts)
        if pre.size:
            signals.position.iloc[pre] = 0
    result = run_backtest(
        frame,
        signals,
        risk=risk,
        costs=costs,
        interval_ms=interval_ms,
        perp=perp,
    )
    trades = result.trades
    if not trades.empty:
        if start_ts is not None:
            trades = trades[trades["entry_ts"] >= start_ts].copy()
        if end_ts is not None:
            trades = trades[trades["entry_ts"] < end_ts].copy()
    counters = {
        "cost_gate_skips": result.cost_gate_skips,
        "min_stop_skips": result.min_stop_skips,
        "limit_orders_placed": result.limit_orders_placed,
        "limit_orders_filled": result.limit_orders_filled,
        "limit_orders_expired": result.limit_orders_expired,
    }
    return trades, counters


def walk_forward_fixed(
    frame: pd.DataFrame,
    strategy: Strategy,
    risk: RiskParams,
    *,
    costs: Costs,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    interval_ms: int = EXEC_INTERVAL_MS,
    perp: bool = True,
    warmup: int = 300,
) -> WalkForwardOutput:
    """Fixed-parameter rolling walk-forward.

    Parameters are fixed before the run; each fold's test window is strictly
    later than its train window and only test-window entries are counted.
    """
    n = len(frame)
    ts = frame["ts"].to_numpy(dtype="int64")
    collected: list[pd.DataFrame] = []
    folds: list[FoldSummary] = []
    counters_total = {
        "cost_gate_skips": 0,
        "min_stop_skips": 0,
        "limit_orders_placed": 0,
        "limit_orders_filled": 0,
        "limit_orders_expired": 0,
    }
    pstr = params_string(strategy, risk)
    fold_idx = 0
    start = 0
    while start + train_bars + test_bars <= n:
        train_end = start + train_bars
        test_start = train_end
        test_end = test_start + test_bars
        slice_start = max(0, test_start - warmup)
        test_slice = frame.iloc[slice_start:test_end].reset_index(drop=True)
        start_ts = int(ts[test_start])
        end_ts = int(ts[test_end - 1])
        trades, counters = run_window(
            test_slice,
            strategy,
            risk,
            costs=costs,
            interval_ms=interval_ms,
            perp=perp,
            warmup=warmup,
            start_ts=start_ts,
            end_ts=int(ts[test_end]) if test_end < n else None,
        )
        for key, value in counters.items():
            counters_total[key] += value
        if not trades.empty:
            trades["fold"] = fold_idx
            trades["params"] = pstr
            collected.append(trades)
        r = trades["r_multiple"].to_numpy(dtype="float64") if not trades.empty else np.zeros(0)
        folds.append(
            FoldSummary(
                fold=fold_idx,
                test_start_ts=start_ts,
                test_end_ts=end_ts,
                trades=int(len(trades)),
                net_r=float(r.sum()) if r.size else 0.0,
                avg_r=float(r.mean()) if r.size else 0.0,
                win_rate=float((r > 0).mean()) if r.size else 0.0,
            )
        )
        fold_idx += 1
        start += step_bars
    if collected:
        trades = pd.concat(collected, ignore_index=True).sort_values("entry_ts").reset_index(drop=True)
    else:
        trades = pd.DataFrame()
    return WalkForwardOutput(trades=trades, folds=folds, counters=counters_total)


def max_drawdown_r(r_multiples: np.ndarray) -> float:
    if r_multiples.size == 0:
        return 0.0
    curve = np.cumsum(r_multiples)
    peak = np.maximum.accumulate(np.r_[0.0, curve])
    dd = peak - np.r_[0.0, curve]
    return float(dd.max())


def equity_drawdown_pct(r_multiples: np.ndarray, risk_per_trade: float = 0.01) -> tuple[float, float]:
    if r_multiples.size == 0:
        return 0.0, 0.0
    step = np.clip(r_multiples * risk_per_trade, -0.999, None)
    curve = np.cumprod(1.0 + step)
    peak = np.maximum.accumulate(np.r_[1.0, curve])
    full = np.r_[1.0, curve]
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (full - peak) / peak
    max_dd = float(-np.nanmin(dd) * 100.0) if np.isfinite(dd).any() else 0.0
    total_return = float((curve[-1] - 1.0) * 100.0)
    return max_dd, total_return


def summarize_trades(trades: pd.DataFrame, *, folds: list[FoldSummary] | None = None) -> dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "trades": 0,
            "net_r": 0.0,
            "avg_r": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "max_dd_pct": 0.0,
            "total_return_pct": 0.0,
            "avg_cost_r": 0.0,
            "avg_fees_r": 0.0,
            "avg_slippage_r": 0.0,
            "avg_funding_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "top5_removed_avg_r": 0.0,
            "top5_removed_net_r": 0.0,
            "positive_folds": 0,
            "fold_count": len(folds) if folds else 0,
            "folds": [],
        }
    r = trades["r_multiple"].to_numpy(dtype="float64")
    r = r[np.isfinite(r)]
    n = int(r.size)
    wins = r[r > 0]
    losses = r[r < 0]
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    pf = (gross_win / gross_loss) if gross_loss > 1e-12 else (float("inf") if gross_win > 0 else 0.0)
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    t_stat = float(r.mean() / (sd / np.sqrt(n))) if sd > 0 and n > 1 else 0.0
    p_value = float(stats.t.sf(t_stat, df=n - 1)) if n > 1 else 1.0
    max_dd_r = max_drawdown_r(r)
    max_dd_pct, total_return_pct = equity_drawdown_pct(r)
    sorted_r = np.sort(r)[::-1]
    remaining = sorted_r[5:] if n > 5 else np.zeros(0)
    fees_r = float(trades["fees_r"].mean()) if "fees_r" in trades else 0.0
    slip_r = float(trades["slippage_r"].mean()) if "slippage_r" in trades else 0.0
    fund_r = float(trades["funding_r"].mean()) if "funding_r" in trades else 0.0
    fold_rows: list[dict[str, Any]] = []
    if folds is not None:
        for f in folds:
            fold_rows.append(
                {
                    "fold": f.fold,
                    "trades": f.trades,
                    "net_r": f.net_r,
                    "avg_r": f.avg_r,
                    "win_rate": f.win_rate,
                }
            )
        positive_folds = sum(1 for f in folds if f.net_r > 0)
        fold_count = len(folds)
    elif "fold" in trades.columns:
        grouped = trades.groupby("fold")["r_multiple"]
        fold_rows = [
            {
                "fold": int(idx),
                "trades": int(len(g)),
                "net_r": float(g.sum()),
                "avg_r": float(g.mean()),
                "win_rate": float((g > 0).mean()),
            }
            for idx, g in grouped
        ]
        positive_folds = sum(1 for row in fold_rows if row["net_r"] > 0)
        fold_count = len(fold_rows)
    else:
        positive_folds = 1 if float(r.sum()) > 0 else 0
        fold_count = 1
    return {
        "trades": n,
        "net_r": float(r.sum()),
        "avg_r": float(r.mean()),
        "win_rate": float(wins.size / n),
        "profit_factor": float(pf),
        "max_dd_r": max_dd_r,
        "max_dd_pct": max_dd_pct,
        "total_return_pct": total_return_pct,
        "avg_cost_r": fees_r + slip_r + fund_r,
        "avg_fees_r": fees_r,
        "avg_slippage_r": slip_r,
        "avg_funding_r": fund_r,
        "avg_win_r": float(wins.mean()) if wins.size else 0.0,
        "avg_loss_r": float(losses.mean()) if losses.size else 0.0,
        "t_stat": t_stat,
        "p_value": p_value,
        "top5_removed_avg_r": float(remaining.mean()) if remaining.size else 0.0,
        "top5_removed_net_r": float(remaining.sum()) if remaining.size else 0.0,
        "positive_folds": positive_folds,
        "fold_count": fold_count,
        "folds": fold_rows,
        "status": "ok" if n >= 300 else "inconclusive (<300 trades)",
    }


def monte_carlo_r(
    r_multiples: np.ndarray,
    *,
    runs: int = 2000,
    seed: int = 42,
    risk_per_trade: float = 0.01,
) -> dict[str, float]:
    arr = np.asarray(r_multiples, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size < 5:
        return {"runs": runs, "trades": int(arr.size), "note": "too few trades"}
    rng = np.random.default_rng(seed)
    sums = np.empty(runs)
    dds_r = np.empty(runs)
    finals = np.empty(runs)
    dds_pct = np.empty(runs)
    for k in range(runs):
        sample = rng.choice(arr, size=arr.size, replace=True)
        sums[k] = sample.sum()
        dds_r[k] = max_drawdown_r(sample)
        step = np.clip(sample * risk_per_trade, -0.999, None)
        curve = np.cumprod(1.0 + step)
        finals[k] = curve[-1]
        peak = np.maximum.accumulate(np.r_[1.0, curve])
        full = np.r_[1.0, curve]
        dd = (full - peak) / peak
        dds_pct[k] = float(-dd.min() * 100.0)
    return {
        "runs": runs,
        "trades": int(arr.size),
        "median_net_r": float(np.median(sums)),
        "p05_net_r": float(np.quantile(sums, 0.05)),
        "p95_net_r": float(np.quantile(sums, 0.95)),
        "p05_return_pct": float((np.quantile(finals, 0.05) - 1.0) * 100.0),
        "median_return_pct": float((np.median(finals) - 1.0) * 100.0),
        "median_max_dd_pct": float(np.median(dds_pct)),
        "p95_max_dd_pct": float(np.quantile(dds_pct, 0.95)),
        "p95_max_dd_r": float(np.quantile(dds_r, 0.95)),
        "median_max_dd_r": float(np.median(dds_r)),
        "ruin_probability": float((finals < 0.5).mean()),
    }


def time_breakdown(trades: pd.DataFrame) -> dict[str, list[dict[str, float | int]]]:
    if trades.empty:
        return {"yearly": [], "quarterly": []}
    ts = trades["entry_ts"].to_numpy(dtype="int64")
    dt = pd.to_datetime(ts, unit="ms", utc=True)
    r = trades["r_multiple"].to_numpy(dtype="float64")
    yearly = []
    for year in sorted(set(dt.year)):
        mask = dt.year == year
        yearly.append(
            {
                "period": str(year),
                "trades": int(mask.sum()),
                "net_r": float(r[mask].sum()),
                "avg_r": float(r[mask].mean()) if mask.any() else 0.0,
            }
        )
    quarters = dt.tz_localize(None).to_period("Q")
    quarterly = []
    for q in sorted(set(quarters)):
        mask = np.asarray(quarters == q)
        quarterly.append(
            {
                "period": str(q),
                "trades": int(mask.sum()),
                "net_r": float(r[mask].sum()),
                "avg_r": float(r[mask].mean()) if mask.any() else 0.0,
            }
        )
    return {"yearly": yearly, "quarterly": quarterly}


def trade_schema_frame(trades: pd.DataFrame) -> pd.DataFrame:
    """Select and order the required deliverable CSV columns."""
    columns = [
        "entry_ts",
        "exit_ts",
        "side",
        "entry_price",
        "exit_price",
        "stop_price",
        "target_price",
        "risk_per_unit",
        "bars_held",
        "exit_reason",
        "gross_r",
        "r_multiple",
        "fees_r",
        "funding_r",
        "slippage_r",
        "level_price",
        "level_type",
        "level_strength",
        "setup_type",
        "regime",
        "fold",
        "params",
    ]
    out = trades.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns]
