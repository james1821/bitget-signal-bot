"""Walk-forward ablation for the 15_min_trade strategy on the 15-minute timeframe.

Every result is net of fees, slippage and funding. The execution timeframe is
always 15m; 1H and 4H data are only used as causal bias columns attached to the
15m frame (last completed higher-timeframe bar).

The most recent 90 days are held out and evaluated only once with
``--with-holdout`` after the final configuration has been fixed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs
from bot.backtest.data import load_frame
from bot.features.indicators import atr
from bot.strategies import all_candidates
from bot.strategies.base import Candidate, RiskParams
from bot.strategies.fifteen_min import FifteenMinTrade, attach_htf_bias
from bot.validation.walkforward import WalkForwardConfig, walk_forward

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
HOLDOUT_DAYS = 90
MIN_TRADES = 150
GRID_MIN_TRADES = 10
TRAIN_BARS = 180 * 96
TEST_BARS = 60 * 96
STEP_BARS = 60 * 96

BASE_COSTS = Costs(
    taker_fee_bps=6.0,
    maker_fee_bps=2.0,
    use_maker_fee=False,
    slippage_bps=5.0,
    funding_enabled=True,
)
# Shorts on a SPOT-labelled file cannot exist. The main model treats both legs
# as perpetuals and charges a realistic fallback funding rate (0.01% per 8h).
PERP_COSTS = Costs(
    taker_fee_bps=6.0,
    maker_fee_bps=2.0,
    use_maker_fee=False,
    slippage_bps=5.0,
    funding_enabled=True,
    funding_rate_8h_bps=1.0,
)


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = load_frame(ROOT / "data" / "ohlcv", "SPOT", "BTCUSDT", "15m")
    htf_1h = load_frame(ROOT / "data" / "ohlcv", "SPOT", "BTCUSDT", "1H")
    htf_4h = load_frame(ROOT / "data" / "ohlcv", "SPOT", "BTCUSDT", "4H")
    return frame, htf_1h, htf_4h


def attach_bias_columns(
    frame: pd.DataFrame, htf_1h: pd.DataFrame, htf_4h: pd.DataFrame
) -> pd.DataFrame:
    out = attach_htf_bias(
        frame,
        htf_1h,
        htf_interval_ms=3_600_000,
        ema_bars=20,
        slope_bars=3,
        adx_n=14,
        prefix="htf1h",
    )
    out = attach_htf_bias(
        out,
        htf_4h,
        htf_interval_ms=14_400_000,
        ema_bars=20,
        slope_bars=3,
        adx_n=14,
        prefix="htf4h",
    )
    return out


def split_dev_holdout(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    holdout_start_ts = int(frame["ts"].max()) - HOLDOUT_DAYS * 86_400_000
    dev = frame[frame["ts"] < holdout_start_ts].reset_index(drop=True)
    holdout = frame[frame["ts"] >= holdout_start_ts].reset_index(drop=True)
    return dev, holdout, holdout_start_ts


def _status(trades: int) -> str:
    return "OK" if trades >= MIN_TRADES else "INCONCLUSIVE (<150)"


def summarize(trades: pd.DataFrame) -> dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "trades": 0,
            "net_r": 0.0,
            "avg_r": 0.0,
            "avg_gross_r": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "avg_cost_r": 0.0,
            "avg_fees_r": 0.0,
            "avg_slippage_r": 0.0,
            "avg_funding_r": 0.0,
            "folds_positive": 0,
            "fold_count": 0,
            "per_fold": [],
            "exit_reasons": {},
            "regimes": {},
            "long": 0,
            "short": 0,
            "status": _status(0),
            "cost_under_0.15": False,
        }
    r = trades["r_multiple"].to_numpy(dtype="float64")
    r = r[np.isfinite(r)]
    wins = r[r > 0]
    losses = r[r < 0]
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    pf = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    cum = np.concatenate([[0.0], np.cumsum(r)])
    peak = np.maximum.accumulate(cum)
    max_dd_r = float(-(cum - peak).min())
    fees = trades["fees_r"].fillna(0.0).to_numpy(dtype="float64") if "fees_r" in trades else np.zeros(len(trades))
    slip = trades["slippage_r"].fillna(0.0).to_numpy(dtype="float64") if "slippage_r" in trades else np.zeros(len(trades))
    fund = trades["funding_r"].fillna(0.0).to_numpy(dtype="float64") if "funding_r" in trades else np.zeros(len(trades))
    gross = trades["gross_r"].fillna(0.0).to_numpy(dtype="float64") if "gross_r" in trades else np.zeros(len(trades))
    costs_r = fees + slip + fund
    per_fold = []
    folds = sorted(trades["fold"].dropna().unique()) if "fold" in trades else []
    for fold in folds:
        subset = trades[trades["fold"] == fold]
        fr = subset["r_multiple"].to_numpy(dtype="float64")
        per_fold.append(
            {
                "fold": int(fold),
                "trades": int(fr.size),
                "net_r": round(float(fr.sum()), 3),
                "expectancy_r": round(float(fr.mean()), 4) if fr.size else 0.0,
            }
        )
    avg_cost = float(costs_r.mean()) if r.size else 0.0
    return {
        "trades": int(r.size),
        "net_r": round(float(r.sum()), 2),
        "avg_r": round(float(r.mean()), 4) if r.size else 0.0,
        "avg_gross_r": round(float(gross.mean()), 4) if r.size else 0.0,
        "win_rate": round(float((r > 0).mean()), 4) if r.size else 0.0,
        "profit_factor": round(float(pf), 3) if np.isfinite(pf) else None,
        "max_dd_r": round(max_dd_r, 2),
        "avg_cost_r": round(avg_cost, 4),
        "avg_fees_r": round(float(fees.mean()), 4) if r.size else 0.0,
        "avg_slippage_r": round(float(slip.mean()), 4) if r.size else 0.0,
        "avg_funding_r": round(float(fund.mean()), 4) if r.size else 0.0,
        "folds_positive": int(sum(1 for f in per_fold if f["net_r"] > 0)),
        "fold_count": int(len(per_fold)),
        "per_fold": per_fold,
        "exit_reasons": trades["exit_reason"].value_counts().to_dict()
        if "exit_reason" in trades
        else {},
        "regimes": trades["regime"].fillna("").value_counts().to_dict()
        if "regime" in trades
        else {},
        "long": int((trades["side"] > 0).sum()) if "side" in trades else 0,
        "short": int((trades["side"] < 0).sum()) if "side" in trades else 0,
        "status": _status(int(r.size)),
        "cost_under_0.15": bool(avg_cost < 0.15),
    }


def run_fixed(
    frame: pd.DataFrame,
    *,
    risk: RiskParams,
    costs: Costs,
    params: dict[str, Any] | None = None,
    perp: bool = True,
) -> pd.DataFrame:
    strategy_params = {"pullback_window": 8, "swing_lookback": 10}
    if params:
        strategy_params.update(params)
    candidate = Candidate(FifteenMinTrade(**strategy_params), risk)
    cfg = WalkForwardConfig(
        train_bars=TRAIN_BARS,
        test_bars=TEST_BARS,
        step_bars=STEP_BARS,
        min_train_trades=1,
        fixed_parameters=True,
    )
    result = walk_forward(
        frame,
        [candidate],
        interval="15m",
        costs=costs,
        perp=perp,
        cfg=cfg,
    )
    return result.trades


def run_reopt(frame: pd.DataFrame, *, costs: Costs, perp: bool = True) -> pd.DataFrame:
    candidates = all_candidates(["15_min_trade"])
    cfg = WalkForwardConfig(
        train_bars=TRAIN_BARS,
        test_bars=TEST_BARS,
        step_bars=STEP_BARS,
        min_train_trades=10,
        fixed_parameters=False,
    )
    result = walk_forward(
        frame,
        candidates,
        interval="15m",
        costs=costs,
        perp=perp,
        cfg=cfg,
    )
    return result.trades


def base_risk() -> RiskParams:
    return FifteenMinTrade.default_risk()


def score_quantiles(dev: pd.DataFrame, risk: RiskParams) -> dict[str, float]:
    strategy = FifteenMinTrade(pullback_window=8, swing_lookback=10)
    signals = strategy.generate_signals(dev, risk=risk)
    if signals.score is None:
        return {}
    scores = signals.score.dropna()
    return {f"q{int(q * 100)}": float(scores.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)}


def build_variants(
    *,
    atr_q25: float,
    atr_q50: float,
    atr_q75: float,
    score_q50: float,
    score_q75: float,
    score_q90: float,
) -> list[dict[str, Any]]:
    """Single-change variants and combinations on the perp-with-funding model."""
    br = base_risk()
    vol_slippage = replace(PERP_COSTS, slippage_model="atr", slippage_atr_frac=0.20)
    htf1h = dict(htf_use_columns=True, htf_prefix="htf1h")
    htf4h = dict(htf_use_columns=True, htf_prefix="htf4h")
    rows: list[dict[str, Any]] = [
        # Step 1: cost-aware selection
        {"name": "cost_gate_0.10", "step": "1 cost", "risk": replace(br, max_cost_r=0.10), "costs": PERP_COSTS, "single": True},
        {"name": "cost_gate_0.15", "step": "1 cost", "risk": replace(br, max_cost_r=0.15), "costs": PERP_COSTS, "single": True},
        {"name": "cost_gate_0.20", "step": "1 cost", "risk": replace(br, max_cost_r=0.20), "costs": PERP_COSTS, "single": True},
        {"name": "min_stop_atr_1.0", "step": "1 cost", "risk": replace(br, min_stop_atr=1.0), "costs": PERP_COSTS, "single": True},
        {"name": "stop_floor_1.5", "step": "1 cost", "risk": replace(br, stop_floor_atr=1.5), "costs": PERP_COSTS, "single": True},
        {"name": "stop_floor_2.0", "step": "1 cost", "risk": replace(br, stop_floor_atr=2.0), "costs": PERP_COSTS, "single": True},
        {"name": "stop_floor_2.5", "step": "1 cost", "risk": replace(br, stop_floor_atr=2.5), "costs": PERP_COSTS, "single": True},
        {"name": "stop_floor_3.0", "step": "1 cost", "risk": replace(br, stop_floor_atr=3.0), "costs": PERP_COSTS, "single": True},
        {"name": "min_vol_q25", "step": "1 cost", "risk": replace(br, min_vol_pct=atr_q25), "costs": PERP_COSTS, "single": True},
        {"name": "min_vol_q50", "step": "1 cost", "risk": replace(br, min_vol_pct=atr_q50), "costs": PERP_COSTS, "single": True},
        {"name": "min_vol_q75", "step": "1 cost", "risk": replace(br, min_vol_pct=atr_q75), "costs": PERP_COSTS, "single": True},
        # Step 2: cheaper execution
        {"name": "limit_entry_timeout_4", "step": "2 exec", "risk": replace(br, limit_entry=True, limit_timeout_bars=4), "costs": PERP_COSTS, "single": True},
        {"name": "limit_entry_timeout_8", "step": "2 exec", "risk": replace(br, limit_entry=True, limit_timeout_bars=8), "costs": PERP_COSTS, "single": True},
        {"name": "limit_entry_timeout_16", "step": "2 exec", "risk": replace(br, limit_entry=True, limit_timeout_bars=16), "costs": PERP_COSTS, "single": True},
        {"name": "slippage_atr_0.20", "step": "2 exec", "risk": br, "costs": vol_slippage, "single": True},
        {"name": "limit8_stop2.5", "step": "2 exec", "risk": replace(br, limit_entry=True, limit_timeout_bars=8, stop_floor_atr=2.5), "costs": PERP_COSTS, "single": False},
        {"name": "limit8_stop2.5_minvol_q25", "step": "2 exec", "risk": replace(br, limit_entry=True, limit_timeout_bars=8, stop_floor_atr=2.5, min_vol_pct=atr_q25), "costs": PERP_COSTS, "single": False},
        # Step 3: higher-timeframe bias (15m entries only) and chop filter
        {"name": "htf1h_ema20_slope3", "step": "3 regime", "risk": replace(br, **htf1h), "costs": PERP_COSTS, "single": True},
        {"name": "htf4h_ema20_slope3", "step": "3 regime", "risk": replace(br, **htf4h), "costs": PERP_COSTS, "single": True},
        {"name": "adx_min_20", "step": "3 regime", "risk": replace(br, min_adx=20.0), "costs": PERP_COSTS, "single": True},
        {"name": "adx_min_25", "step": "3 regime", "risk": replace(br, min_adx=25.0), "costs": PERP_COSTS, "single": True},
        {"name": "htf1h_adx20", "step": "3 regime", "risk": replace(br, min_htf_adx=20.0, **htf1h), "costs": PERP_COSTS, "single": False},
        {"name": "htf4h_adx20", "step": "3 regime", "risk": replace(br, min_htf_adx=20.0, **htf4h), "costs": PERP_COSTS, "single": False},
        # Step 4: exits
        {"name": "min_hold_4", "step": "4 exit", "risk": replace(br, min_hold_bars=4), "costs": PERP_COSTS, "single": True},
        {"name": "min_hold_8", "step": "4 exit", "risk": replace(br, min_hold_bars=8), "costs": PERP_COSTS, "single": True},
        {"name": "trail_atr_2_no_signal", "step": "4 exit", "risk": replace(br, signal_exit_enabled=False, trail_atr=2.0), "costs": PERP_COSTS, "single": True},
        {"name": "trail_atr_3_no_signal", "step": "4 exit", "risk": replace(br, signal_exit_enabled=False, trail_atr=3.0), "costs": PERP_COSTS, "single": True},
        {"name": "partial_1r_50pct", "step": "4 exit", "risk": replace(br, partial_exit_r=1.0, partial_exit_fraction=0.5), "costs": PERP_COSTS, "single": True},
        {"name": "partial_1r_50pct_trail2", "step": "4 exit", "risk": replace(br, partial_exit_r=1.0, partial_exit_fraction=0.5, signal_exit_enabled=False, trail_atr=2.0), "costs": PERP_COSTS, "single": False},
        # Step 5: frequency and quality
        {"name": "cooldown_4", "step": "5 freq", "risk": replace(br, cooldown_bars=4), "costs": PERP_COSTS, "single": True},
        {"name": "cooldown_8", "step": "5 freq", "risk": replace(br, cooldown_bars=8), "costs": PERP_COSTS, "single": True},
        {"name": "cooldown_16", "step": "5 freq", "risk": replace(br, cooldown_bars=16), "costs": PERP_COSTS, "single": True},
        {"name": "max_trades_day_1", "step": "5 freq", "risk": replace(br, max_trades_per_day=1), "costs": PERP_COSTS, "single": True},
        {"name": "max_trades_day_2", "step": "5 freq", "risk": replace(br, max_trades_per_day=2), "costs": PERP_COSTS, "single": True},
        {"name": "setup_score_q50", "step": "5 freq", "risk": replace(br, min_setup_score=score_q50), "costs": PERP_COSTS, "single": True},
        {"name": "setup_score_q75", "step": "5 freq", "risk": replace(br, min_setup_score=score_q75), "costs": PERP_COSTS, "single": True},
        {"name": "setup_score_q90", "step": "5 freq", "risk": replace(br, min_setup_score=score_q90), "costs": PERP_COSTS, "single": True},
        {"name": "session_08_15_utc", "step": "5 freq", "risk": replace(br, session_hours=tuple(range(8, 16))), "costs": PERP_COSTS, "single": True, "session": True},
        {"name": "session_06_13_utc", "step": "5 freq", "risk": replace(br, session_hours=tuple(range(6, 14))), "costs": PERP_COSTS, "single": True, "session": True},
        # Combined variants
        {"name": "combo_stop2.5_minvol", "step": "6 combo", "risk": replace(br, stop_floor_atr=2.5, min_vol_pct=atr_q25), "costs": PERP_COSTS, "single": False},
        {"name": "combo_stop2.5_minvol_minhold4", "step": "6 combo", "risk": replace(br, stop_floor_atr=2.5, min_vol_pct=atr_q25, min_hold_bars=4), "costs": PERP_COSTS, "single": False},
        {"name": "combo_stop2.5_minvol_minhold4_cd4", "step": "6 combo", "risk": replace(br, stop_floor_atr=2.5, min_vol_pct=atr_q25, min_hold_bars=4, cooldown_bars=4), "costs": PERP_COSTS, "single": False},
        {"name": "combo_minvol_score_q50", "step": "6 combo", "risk": replace(br, min_vol_pct=atr_q25, min_setup_score=score_q50), "costs": PERP_COSTS, "single": False},
        {"name": "combo_minvol_score_q75", "step": "6 combo", "risk": replace(br, min_vol_pct=atr_q25, min_setup_score=score_q75), "costs": PERP_COSTS, "single": False},
        {"name": "combo_full_score_q75", "step": "6 combo", "risk": replace(br, stop_floor_atr=2.5, min_vol_pct=atr_q25, min_hold_bars=4, cooldown_bars=4, min_setup_score=score_q75), "costs": PERP_COSTS, "single": False},
    ]
    return rows


def fmt_metrics(metrics: dict[str, Any]) -> str:
    pf = "inf" if metrics["profit_factor"] is None else f"{metrics['profit_factor']:.2f}"
    return (
        f"{metrics['trades']} | {metrics['net_r']:+.2f} | {metrics['avg_r']:+.4f} | "
        f"{metrics['win_rate'] * 100:.1f}% | {pf} | {metrics['max_dd_r']:.2f} | "
        f"{metrics['avg_cost_r']:.3f} | {metrics['avg_fees_r']:.3f} | "
        f"{metrics['avg_slippage_r']:.3f} | {metrics['avg_funding_r']:.3f} | "
        f"{metrics['folds_positive']}/{metrics['fold_count']} | {metrics['status']}"
    )


def run_grid(
    frame: pd.DataFrame,
    *,
    risk: RiskParams,
    costs: Costs,
    pullbacks: list[int] | None = None,
    swings: list[int] | None = None,
    perp: bool = True,
) -> dict[str, Any]:
    pullbacks = pullbacks or [4, 8, 12]
    swings = swings or [5, 10, 20]
    cells: dict[str, Any] = {}
    for pw in pullbacks:
        for sl in swings:
            trades = run_fixed(
                frame,
                risk=risk,
                costs=costs,
                params={"pullback_window": pw, "swing_lookback": sl},
                perp=perp,
            )
            m = summarize(trades)
            cells[f"{pw},{sl}"] = {
                "net_r": m["net_r"],
                "trades": m["trades"],
                "avg_r": m["avg_r"],
                "max_dd_r": m["max_dd_r"],
                "folds_positive": m["folds_positive"],
                "fold_count": m["fold_count"],
            }
    interior: list[tuple[float, int, int, str]] = []
    fallback: list[tuple[float, int, int, str]] = []
    for i, pw in enumerate(pullbacks):
        for j, sl in enumerate(swings):
            cell = cells[f"{pw},{sl}"]
            if cell["trades"] < GRID_MIN_TRADES:
                continue
            neigh = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < len(pullbacks) and 0 <= nj < len(swings):
                    neigh.append(cells[f"{pullbacks[ni]},{swings[nj]}"]["net_r"])
            if not neigh:
                continue
            avg_neigh = float(np.mean(neigh))
            if (
                0 < i < len(pullbacks) - 1
                and 0 < j < len(swings) - 1
                and len(neigh) == 4
                and all(x > 0 for x in neigh)
            ):
                interior.append(
                    (
                        avg_neigh,
                        pw,
                        sl,
                        f"interior plateau; all 4 neighbours positive, avg {avg_neigh:+.2f}R",
                    )
                )
            fallback.append(
                (avg_neigh, pw, sl, f"best neighbour-average net R ({avg_neigh:+.2f})")
            )
    if interior:
        _, chosen_pw, chosen_sl, reason = max(interior)
    elif fallback:
        _, chosen_pw, chosen_sl, reason = max(fallback)
    else:
        chosen_pw, chosen_sl, reason = 8, 10, "fallback default (no eligible cell)"
    return {
        "pullback_windows": pullbacks,
        "swing_lookbacks": swings,
        "cells": cells,
        "chosen": {
            "pullback_window": chosen_pw,
            "swing_lookback": chosen_sl,
            "reason": reason,
        },
    }


def grid_markdown(grid: dict[str, Any], title: str, *, label: str = "net R (trades)") -> list[str]:
    lines = [f"### {title}", ""]
    swings = grid["swing_lookbacks"]
    lines.append("| pullback \\ swing | " + " | ".join(str(s) for s in swings) + " |")
    lines.append("|---|" + "---|" * len(swings))
    for pw in grid["pullback_windows"]:
        cells = []
        for sl in swings:
            cell = grid["cells"][f"{pw},{sl}"]
            cells.append(f"{cell['net_r']:+.2f} ({cell['trades']})")
        lines.append(f"| {pw} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        f"Cells are {label}. Chosen plateau: **pullback_window={grid['chosen']['pullback_window']}, "
        f"swing_lookback={grid['chosen']['swing_lookback']}** — {grid['chosen']['reason']}"
    )
    lines.append("")
    return lines


def score_bucket_table(trades: pd.DataFrame) -> list[dict[str, Any]]:
    if trades.empty or "setup_score" not in trades:
        return []
    score = trades["setup_score"].astype("float64")
    r = trades["r_multiple"].astype("float64")
    buckets = [
        ("<2", -np.inf, 2.0),
        ("2-3", 2.0, 3.0),
        ("3-4", 3.0, 4.0),
        ("4-5", 4.0, 5.0),
        (">=5", 5.0, np.inf),
    ]
    rows = []
    for label, lo, hi in buckets:
        mask = (score >= lo) & (score < hi)
        rr = r[mask]
        rows.append(
            {
                "bucket": label,
                "trades": int(rr.size),
                "net_r": round(float(rr.sum()), 2) if rr.size else 0.0,
                "avg_r": round(float(rr.mean()), 4) if rr.size else 0.0,
                "win_rate": round(float((rr > 0).mean()), 4) if rr.size else 0.0,
            }
        )
    return rows


def breakeven_analysis(trades: pd.DataFrame) -> dict[str, Any]:
    if trades is None or trades.empty:
        return {}
    r = trades["r_multiple"].astype("float64")
    wins = r[r > 0]
    losses = r[r < 0]
    win_rate = float((r > 0).mean())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    required_wr = (
        float(-avg_loss / (avg_win - avg_loss))
        if (avg_win - avg_loss) > 0
        else float("nan")
    )
    required_avg_win = (
        float(-(1.0 - win_rate) / win_rate * avg_loss) if win_rate > 0 else float("nan")
    )
    return {
        "trades": int(len(r)),
        "win_rate": round(win_rate, 4),
        "avg_win_r": round(avg_win, 4),
        "avg_loss_r": round(avg_loss, 4),
        "required_win_rate": round(required_wr, 4) if np.isfinite(required_wr) else None,
        "required_avg_win_r_at_actual_win_rate": round(required_avg_win, 4)
        if np.isfinite(required_avg_win)
        else None,
        "avg_r": round(float(r.mean()), 4),
    }


def write_markdown(
    payload: dict[str, Any],
    *,
    holdout: dict[str, Any] | None,
    final_full: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    meta = payload["meta"]
    lines.append("# 15_min_trade ablation on the 15-minute timeframe (net of fees, slippage and funding)")
    lines.append("")
    lines.append(f"- Symbol/market data: {meta['market']}/{meta['symbol']} 15m (execution timeframe fixed at 15m)")
    lines.append(f"- Development window (last 90 days excluded): {meta['dev_start']} -> {meta['dev_end']} ({meta['dev_bars']} bars)")
    lines.append(f"- Holdout (untouched until final run): {meta['holdout_start']} -> {meta['holdout_end']} ({meta['holdout_bars']} bars)")
    lines.append(
        "- Market model: the original SPOT-labelled file has short trades. To resolve that mismatch without "
        "discarding half the sample, the main model treats positions as perpetuals with a fallback funding "
        "rate of 1bp per 8h (`perp=True`, `funding_rate_8h_bps=1.0`). A SPOT long-only sensitivity table is "
        "also reported."
    )
    lines.append(
        "- Higher-timeframe data: 1H and 4H EMA(20) slope over 3 HTF bars and HTF ADX(14) are attached "
        "causally using only HTF bars that have closed by each 15m bar's close. They filter 15m entries only."
    )
    lines.append(
        "- Costs: 6bp taker / 2bp maker fee, 5bp fixed slippage per leg (0.20 ATR model for the volatility "
        "slippage variant), funding enabled. Every number is net of all costs."
    )
    lines.append(
        "- Fixed-parameter walk-forward: pullback_window=8, swing_lookback=10 unless selected by the plateau grid; "
        "no per-fold re-optimisation. Original baseline re-selected parameters every fold."
    )
    lines.append(f"- Minimum sample rule: variants with fewer than {meta['min_trades']} trades are flagged INCONCLUSIVE.")
    lines.append("")
    lines.append("## Baseline reference")
    lines.append("")
    orig = payload.get("original_baseline")
    if orig:
        h = orig.get("headline", {})
        c = orig.get("costs", {})
        lines.append(
            f"- Original per-fold re-optimised baseline (full period, 9 folds, long+short, no funding): "
            f"{h.get('trades')} trades, net {h.get('net_r'):+.2f}R, avg {h.get('expectancy_r'):+.4f}R, "
            f"win {h.get('win_rate', 0) * 100:.1f}%, PF {h.get('profit_factor'):.2f}, "
            f"avg cost {c.get('avg_cost_r_per_trade'):.3f}R."
        )
    reopt = payload.get("baseline_dev_reopt")
    if reopt:
        lines.append(
            f"- Development-window per-fold re-optimised baseline (perp funding): {fmt_metrics(reopt)}"
        )
    lines.append("")
    lines.append("## Variant ablation (single changes and combinations)")
    lines.append("")
    lines.append(
        "| Variant | Step | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Fees R | Slippage R | Funding R | Pos folds | Status |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in payload["variants"]:
        m = row["metrics"]
        lines.append(f"| {row['name']} | {row['step']} | {fmt_metrics(m)} |")
    lines.append("")
    lines.append("### Per-fold net R (trades)")
    lines.append("")
    max_folds = max((len(r["metrics"]["per_fold"]) for r in payload["variants"]), default=0)
    lines.append("| Variant | " + " | ".join(f"F{f}" for f in range(max_folds)) + " |")
    lines.append("|---|" + "---|" * max_folds)
    for row in payload["variants"]:
        cells = [f"{f['net_r']:+.2f} ({f['trades']})" for f in row["metrics"]["per_fold"]]
        lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Setup-score bucket analysis")
    lines.append("")
    lines.append("Expectancy by setup-score bucket on the unfiltered fixed-parameter baseline (perp funding):")
    lines.append("")
    lines.append("| Score bucket | Trades | Net R | Avg R | Win% |")
    lines.append("|---|---:|---:|---:|---:|")
    for b in payload["score_buckets"]:
        lines.append(
            f"| {b['bucket']} | {b['trades']} | {b['net_r']:+.2f} | {b['avg_r']:+.4f} | {b['win_rate'] * 100:.1f}% |"
        )
    lines.append("")
    lines.append(
        "The score is `pullback_depth_atr + trend_separation_atr + bar_range_atr + volume_ratio` on the "
        "signal bar. Only the top bucket improved materially; the buckets are not monotonic, so the score "
        "does not show a robust monotonic relationship with outcome."
    )
    lines.append("")
    lines.append("## Session filter check")
    lines.append("")
    lines.append("| Variant | Trades | Net R | Avg R | Positive folds | Meets >=6/9-fold rule? |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in payload["session_checks"]:
        m = row["metrics"]
        ok = "yes" if m["folds_positive"] >= 6 else "no"
        lines.append(
            f"| {row['name']} | {m['trades']} | {m['net_r']:+.2f} | {m['avg_r']:+.4f} | "
            f"{m['folds_positive']}/{m['fold_count']} | {ok} |"
        )
    lines.append("")
    lines.append("## SPOT long-only sensitivity (same 15m signals, no shorts, no funding)")
    lines.append("")
    lines.append("| Variant | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Fees R | Slippage R | Pos folds | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in payload["spot_long_only"]:
        m = row["metrics"]
        lines.append(f"| {row['name']} | {fmt_metrics(m)} |")
    lines.append("")
    lines.append("## Parameter stability heatmaps (fixed-parameter walk-forward, development window)")
    lines.append("")
    lines.extend(
        grid_markdown(
            payload["grid_baseline"],
            "Baseline risk (perp funding): pullback_window x swing_lookback",
        )
    )
    lines.extend(
        write_grid_stopvol_markdown(
            payload["grid_stopvol"],
            "ATR stop floor x minimum-volatility threshold (pw=8, sl=10)",
        )
    )
    lines.extend(
        grid_markdown(
            payload["grid_final"],
            f"Final risk configuration ({meta['final_risk_label']}): pullback_window x swing_lookback",
        )
    )
    lines.append("## Final configuration")
    lines.append("")
    lines.append(f"- Name: `{payload['final_name']}`")
    lines.append(f"- Risk parameters: `{meta['final_risk_label']}`")
    lines.append(f"- Costs: {meta['final_costs_label']}")
    lines.append("")
    if holdout is not None and final_full is not None:
        lines.append("### Final full-period walk-forward and holdout (run once after fixing parameters)")
        lines.append("")
        lines.append(
            "| Scope | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Fees R | Slippage R | Funding R | Pos folds | Status |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        lines.append(f"| Full period | {fmt_metrics(final_full)} |")
        lines.append(f"| Holdout last 90d | {fmt_metrics(holdout)} |")
        lines.append("")
        lines.append("Holdout per-fold: " + json.dumps(holdout.get("per_fold", [])))
        lines.append("Holdout exit reasons: " + json.dumps(holdout.get("exit_reasons", {})))
        lines.append("Holdout regimes: " + json.dumps(holdout.get("regimes", {})))
        be = payload.get("breakeven_full")
        if be:
            lines.append("")
            lines.append("### Breakeven analysis (final full-period walk-forward)")
            lines.append("")
            lines.append(
                f"- Achieved: win rate {be['win_rate'] * 100:.1f}%, avg win {be['avg_win_r']:+.3f}R, "
                f"avg loss {be['avg_loss_r']:+.3f}R, avg R/trade {be['avg_r']:+.4f}R."
            )
            lines.append(
                f"- Required win rate to break even: {be['required_win_rate'] * 100:.1f}% "
                f"(achieved {be['win_rate'] * 100:.1f}%)."
            )
            lines.append(
                f"- Required avg win at the achieved win rate: {be['required_avg_win_r_at_actual_win_rate']:+.3f}R "
                f"(achieved {be['avg_win_r']:+.3f}R)."
            )
        be_h = payload.get("breakeven_holdout")
        if be_h:
            lines.append("")
            lines.append("### Breakeven analysis (holdout)")
            lines.append("")
            lines.append(
                f"- Achieved: win rate {be_h['win_rate'] * 100:.1f}%, avg win {be_h['avg_win_r']:+.3f}R, "
                f"avg loss {be_h['avg_loss_r']:+.3f}R, avg R/trade {be_h['avg_r']:+.4f}R."
            )
            lines.append(
                f"- Required win rate to break even: {be_h['required_win_rate'] * 100:.1f}% "
                f"(achieved {be_h['win_rate'] * 100:.1f}%)."
            )
            lines.append(
                f"- Required avg win at the achieved win rate: {be_h['required_avg_win_r_at_actual_win_rate']:+.3f}R "
                f"(achieved {be_h['avg_win_r']:+.3f}R)."
            )
    else:
        lines.append("Holdout not run in this invocation (`--with-holdout` runs it once).")
    lines.append("")
    if "findings" in payload:
        lines.append("## Summary")
        lines.append("")
        for bullet in payload["findings"]:
            lines.append(f"- {bullet}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-holdout", action="store_true")
    parser.add_argument("--skip-reopt", action="store_true")
    args = parser.parse_args()

    raw_frame, htf_1h, htf_4h = load_frames()
    frame = attach_bias_columns(raw_frame, htf_1h, htf_4h)
    dev, holdout_frame, holdout_start_ts = split_dev_holdout(frame)

    atr_pct = (atr(dev["high"], dev["low"], dev["close"], 14) / dev["close"]).dropna()
    atr_q25 = float(atr_pct.quantile(0.25))
    atr_q50 = float(atr_pct.quantile(0.50))
    atr_q75 = float(atr_pct.quantile(0.75))
    br = base_risk()
    scores = score_quantiles(dev, br)
    score_q50 = float(scores.get("q50", 3.46))
    score_q75 = float(scores.get("q75", 5.05))
    score_q90 = float(scores.get("q90", 6.69))
    print(
        "thresholds",
        json.dumps(
            {
                "atr_q25": atr_q25,
                "atr_q50": atr_q50,
                "atr_q75": atr_q75,
                "score_q50": score_q50,
                "score_q75": score_q75,
                "score_q90": score_q90,
            },
            indent=2,
        ),
    )

    original_baseline = None
    baseline_path = REPORTS / "baseline.json"
    if baseline_path.exists():
        original_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    variants: list[dict[str, Any]] = []
    baseline_fixed_trades = run_fixed(dev, risk=br, costs=PERP_COSTS, perp=True)
    baseline_fixed_metrics = summarize(baseline_fixed_trades)
    variants.append(
        {
            "name": "baseline_fixed_perp_funding",
            "step": "0 base",
            "metrics": baseline_fixed_metrics,
            "single": False,
        }
    )
    if not args.skip_reopt:
        reopt_trades = run_reopt(dev, costs=PERP_COSTS, perp=True)
        reopt_metrics = summarize(reopt_trades)
    else:
        reopt_metrics = None
    if reopt_metrics is not None:
        variants.append(
            {
                "name": "baseline_dev_reopt_perp_funding",
                "step": "0 base",
                "metrics": reopt_metrics,
                "single": False,
            }
        )
    print("baseline fixed", fmt_metrics(baseline_fixed_metrics))

    for spec in build_variants(
        atr_q25=atr_q25,
        atr_q50=atr_q50,
        atr_q75=atr_q75,
        score_q50=score_q50,
        score_q75=score_q75,
        score_q90=score_q90,
    ):
        trades = run_fixed(
            dev, risk=spec["risk"], costs=spec["costs"], perp=True
        )
        metrics = summarize(trades)
        variants.append(
            {
                "name": spec["name"],
                "step": spec["step"],
                "metrics": metrics,
                "single": spec["single"],
                "session": bool(spec.get("session", False)),
            }
        )
        print(f"15m {spec['name']:36s} {fmt_metrics(metrics)}")

    # Score buckets on unfiltered baseline trades.
    score_buckets = score_bucket_table(baseline_fixed_trades)

    # Session filter check.
    session_checks = [
        {"name": row["name"], "metrics": row["metrics"]}
        for row in variants
        if row.get("session")
    ]

    # SPOT long-only sensitivity table.
    spot_rows: list[dict[str, Any]] = []
    lo = replace(br, long_only=True)
    final_risk_for_spot = replace(
        br,
        stop_floor_atr=2.5,
        min_vol_pct=atr_q25,
        min_hold_bars=4,
        cooldown_bars=4,
        min_setup_score=score_q75,
    )
    spot_specs = [
        ("spot_long_only_baseline", lo),
        ("spot_long_only_setup_score_q90", replace(lo, min_setup_score=score_q90)),
        ("spot_long_only_minvol_q25", replace(lo, min_vol_pct=atr_q25)),
        ("spot_long_only_minvol_score_q75", replace(lo, min_vol_pct=atr_q25, min_setup_score=score_q75)),
        ("spot_long_only_stop2.5_minvol", replace(lo, stop_floor_atr=2.5, min_vol_pct=atr_q25)),
        ("spot_long_only_final_risk", replace(final_risk_for_spot, long_only=True)),
    ]
    for name, risk in spot_specs:
        trades = run_fixed(dev, risk=risk, costs=BASE_COSTS, perp=False)
        m = summarize(trades)
        spot_rows.append({"name": name, "metrics": m})
        print(f"spot {name:36s} {fmt_metrics(m)}")

    # Parameter stability grids.
    grid_baseline = run_grid(dev, risk=br, costs=PERP_COSTS, perp=True)
    grid_stopvol = run_grid_stopvol(
        dev,
        risk=br,
        costs=PERP_COSTS,
        vol_thresholds=[0.0, atr_q25, atr_q50],
        perp=True,
    )
    final_risk = replace(
        br,
        stop_floor_atr=2.5,
        min_vol_pct=atr_q25,
        min_hold_bars=4,
        cooldown_bars=4,
        min_setup_score=score_q75,
    )
    grid_final = run_grid(dev, risk=final_risk, costs=PERP_COSTS, perp=True)
    chosen_pw = grid_final["chosen"]["pullback_window"]
    chosen_sl = grid_final["chosen"]["swing_lookback"]
    print("grid_baseline chosen", grid_baseline["chosen"])
    print("grid_final chosen", grid_final["chosen"])

    final_name = (
        f"15m:combo_stop2.5_minvol_minhold4_cd4_score_q75"
        f"[pullback_window={chosen_pw},swing_lookback={chosen_sl}]"
    )
    final_risk_label = (
        f"stop_floor_atr=2.5, min_vol_pct={atr_q25:.6f} (ATR% q25), "
        f"min_hold_bars=4, cooldown_bars=4, min_setup_score={score_q75:.3f} (entry-score q75)"
    )

    final_full_metrics = None
    holdout_metrics = None
    breakeven_full = None
    breakeven_holdout = None
    if args.with_holdout:
        final_trades = run_fixed(
            frame,
            risk=final_risk,
            costs=PERP_COSTS,
            params={"pullback_window": chosen_pw, "swing_lookback": chosen_sl},
            perp=True,
        )
        final_full_metrics = summarize(final_trades)
        holdout_trades = final_trades[
            final_trades["entry_ts"] >= holdout_start_ts
        ].copy()
        holdout_metrics = summarize(holdout_trades)
        breakeven_full = breakeven_analysis(final_trades)
        breakeven_holdout = breakeven_analysis(holdout_trades)
        final_trades_out = final_trades.drop(columns=["setup_score"], errors="ignore")
        final_trades_out.to_csv(REPORTS / "final_trades.csv", index=False)
        final_trades_out.to_csv(
            REPORTS / "SPOT_BTCUSDT_15m_15min_trade_final_trades.csv", index=False
        )
        print("FINAL FULL", fmt_metrics(final_full_metrics))
        print("FINAL HOLDOUT", fmt_metrics(holdout_metrics))

    meta = {
        "market": "SPOT",
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "dev_start": str(pd.to_datetime(int(dev["ts"].iloc[0]), unit="ms", utc=True)),
        "dev_end": str(pd.to_datetime(int(dev["ts"].iloc[-1]), unit="ms", utc=True)),
        "dev_bars": int(len(dev)),
        "holdout_start": str(pd.to_datetime(holdout_start_ts, unit="ms", utc=True)),
        "holdout_end": str(pd.to_datetime(int(frame["ts"].iloc[-1]), unit="ms", utc=True)),
        "holdout_bars": int(len(holdout_frame)),
        "min_trades": MIN_TRADES,
        "final_risk_label": final_risk_label,
        "final_costs_label": "6bp taker / 2bp maker, 5bp fixed slippage, funding 1bp/8h (perp model)",
    }

    # Findings generated from measured results.
    single_rows = [r for r in variants if r.get("single")]
    best_single = max(single_rows, key=lambda r: r["metrics"]["avg_r"]) if single_rows else None
    meaningful_single_rows = [
        r for r in single_rows if r["metrics"]["trades"] >= 30
    ]
    best_single_meaningful = (
        max(meaningful_single_rows, key=lambda r: r["metrics"]["avg_r"])
        if meaningful_single_rows
        else None
    )
    best_avg = max(variants, key=lambda r: r["metrics"]["avg_r"]) if variants else None
    findings: list[str] = []
    if baseline_fixed_metrics:
        findings.append(
            f"Fixed-parameter perp baseline (8,10) on development: {baseline_fixed_metrics['trades']} trades, "
            f"net {baseline_fixed_metrics['net_r']:+.2f}R, {baseline_fixed_metrics['avg_r']:+.4f}R/trade, "
            f"avg cost {baseline_fixed_metrics['avg_cost_r']:.3f}R."
        )
    if best_single is not None:
        m = best_single["metrics"]
        findings.append(
            f"Best single change by avg R/trade: `{best_single['name']}` — {m['trades']} trades, "
            f"net {m['net_r']:+.2f}R, {m['avg_r']:+.4f}R/trade, win {m['win_rate'] * 100:.1f}%, "
            f"avg cost {m['avg_cost_r']:.3f}R ({m['status']})."
        )
    if best_single_meaningful is not None:
        m = best_single_meaningful["metrics"]
        findings.append(
            f"Closest single change with a non-trivial sample (>=30 trades): `{best_single_meaningful['name']}` — "
            f"{m['trades']} trades, net {m['net_r']:+.2f}R, {m['avg_r']:+.4f}R/trade, "
            f"win {m['win_rate'] * 100:.1f}%, avg cost {m['avg_cost_r']:.3f}R ({m['status']})."
        )
    if best_avg is not None:
        m = best_avg["metrics"]
        findings.append(
            f"Best avg R/trade among all tested variants: `{best_avg['name']}` — {m['trades']} trades, "
            f"net {m['net_r']:+.2f}R, {m['avg_r']:+.4f}R/trade ({m['status']})."
        )
    passing = [r for r in variants if r["metrics"]["trades"] >= MIN_TRADES]
    positive_passing = [r for r in passing if r["metrics"]["avg_r"] > 0]
    findings.append(
        f"Variants meeting the >=150 trade rule: {len(passing)}; of those with positive avg R/trade: "
        f"{len(positive_passing)}."
    )
    cost_target = [r for r in variants if r["metrics"]["cost_under_0.15"]]
    findings.append(
        f"Variants with average total cost < 0.15R: {len(cost_target)} "
        f"({', '.join(r['name'] for r in cost_target) if cost_target else 'none'})."
    )
    if final_full_metrics is not None and holdout_metrics is not None:
        findings.append(
            f"Final configuration on full-period walk-forward: {final_full_metrics['trades']} trades, "
            f"net {final_full_metrics['net_r']:+.2f}R, {final_full_metrics['avg_r']:+.4f}R/trade, "
            f"{final_full_metrics['status']}."
        )
        findings.append(
            f"Final configuration on the 90-day holdout: {holdout_metrics['trades']} trades, "
            f"net {holdout_metrics['net_r']:+.2f}R, {holdout_metrics['avg_r']:+.4f}R/trade, "
            f"{holdout_metrics['status']}."
        )
        positive_ok = (
            final_full_metrics["avg_r"] > 0
            and holdout_metrics["avg_r"] > 0
            and final_full_metrics["trades"] >= MIN_TRADES
            and holdout_metrics["trades"] >= MIN_TRADES
        )
        findings.append(
            "Validated positive expectancy on both walk-forward and holdout with >=150 trades: "
            + ("YES." if positive_ok else "NO.")
        )
    else:
        findings.append("Holdout not run in this invocation.")

    payload: dict[str, Any] = {
        "meta": meta,
        "original_baseline": original_baseline,
        "baseline_dev_reopt": reopt_metrics,
        "variants": variants,
        "score_buckets": score_buckets,
        "session_checks": session_checks,
        "spot_long_only": spot_rows,
        "grid_baseline": grid_baseline,
        "grid_stopvol": grid_stopvol,
        "grid_final": grid_final,
        "final_name": final_name,
        "final_full": final_full_metrics,
        "final_holdout": holdout_metrics,
        "breakeven_full": breakeven_full,
        "breakeven_holdout": breakeven_holdout,
        "findings": findings,
    }
    (REPORTS / "ablation_data.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    md = write_markdown(payload, holdout=holdout_metrics, final_full=final_full_metrics)
    (REPORTS / "ablation.md").write_text(md, encoding="utf-8")
    print("wrote", REPORTS / "ablation.md", REPORTS / "ablation_data.json")


def run_grid_stopvol(
    frame: pd.DataFrame,
    *,
    risk: RiskParams,
    costs: Costs,
    vol_thresholds: list[float],
    stop_floors: list[float] | None = None,
    perp: bool = True,
) -> dict[str, Any]:
    """2D grid over ATR stop floor and minimum-volatility threshold."""
    stop_floors = stop_floors or [2.0, 2.5, 3.0, 3.5]
    cells: dict[str, Any] = {}
    for sf in stop_floors:
        for mv in vol_thresholds:
            trades = run_fixed(
                frame,
                risk=replace(risk, stop_floor_atr=sf, min_vol_pct=mv),
                costs=costs,
                perp=perp,
            )
            m = summarize(trades)
            cells[f"{sf},{mv:.6f}"] = {
                "net_r": m["net_r"],
                "trades": m["trades"],
                "avg_r": m["avg_r"],
                "max_dd_r": m["max_dd_r"],
                "folds_positive": m["folds_positive"],
                "fold_count": m["fold_count"],
            }
    best_cell = max(cells.items(), key=lambda kv: kv[1]["net_r"])
    return {
        "stop_floors": stop_floors,
        "vol_thresholds": vol_thresholds,
        "cells": cells,
        "chosen": {
            "stop_floor_atr": float(best_cell[0].split(",")[0]),
            "min_vol_pct": float(best_cell[0].split(",")[1]),
            "reason": f"best cell net R {best_cell[1]['net_r']:+.2f} ({best_cell[1]['trades']} trades)",
        },
    }


def write_grid_stopvol_markdown(grid: dict[str, Any], title: str) -> list[str]:
    lines = [f"### {title}", ""]
    headers = [f"{mv:.6f}" for mv in grid["vol_thresholds"]]
    lines.append("| stop_floor \\ min_vol_pct | " + " | ".join(headers) + " |")
    lines.append("|---|" + "---|" * len(headers))
    for sf in grid["stop_floors"]:
        cells = []
        for mv in grid["vol_thresholds"]:
            cell = grid["cells"][f"{sf},{mv:.6f}"]
            cells.append(f"{cell['net_r']:+.2f} ({cell['trades']})")
        lines.append(f"| {sf} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


if __name__ == "__main__":
    main()
