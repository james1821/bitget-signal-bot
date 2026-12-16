"""Walk-forward ablation for the 15_min_trade strategy.

Development results exclude the most recent 90 days, which are held out and
evaluated only once with ``--with-holdout`` after the final configuration is
fixed. Every reported number includes fees and slippage.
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
from bot.backtest.runner import run_candidate, warmup_bars
from bot.strategies import all_candidates
from bot.strategies.base import Candidate, RiskParams
from bot.strategies.fifteen_min import FifteenMinTrade
from bot.validation.walkforward import WalkForwardConfig, walk_forward

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
HOLDOUT_DAYS = 90
MIN_TRADES = 150

BASE_COSTS = Costs(
    taker_fee_bps=6.0,
    maker_fee_bps=2.0,
    use_maker_fee=False,
    slippage_bps=5.0,
    funding_enabled=True,
)


def timeframe_windows(timeframe: str) -> tuple[int, int, int]:
    """Equivalent 180d train / 60d test / 60d step windows per timeframe."""
    bars_per_day = {"15m": 96, "1H": 24, "4H": 6}[timeframe]
    return 180 * bars_per_day, 60 * bars_per_day, 60 * bars_per_day


def htf_params(timeframe: str) -> tuple[int, int]:
    """4H EMA-20 slope over 3 4H bars, expressed in base-timeframe bars."""
    scale = {"15m": 16, "1H": 4, "4H": 1}[timeframe]
    return 20 * scale, 3 * scale


def split_dev_holdout(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    holdout_start_ts = int(frame["ts"].max()) - HOLDOUT_DAYS * 86_400_000
    dev = frame[frame["ts"] < holdout_start_ts].reset_index(drop=True)
    holdout = frame[frame["ts"] >= holdout_start_ts].reset_index(drop=True)
    return dev, holdout, holdout_start_ts


def summarize(trades: pd.DataFrame) -> dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "trades": 0,
            "net_r": 0.0,
            "avg_r": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "avg_cost_r": 0.0,
            "folds_positive": 0,
            "fold_count": 0,
            "per_fold": [],
            "exit_reasons": {},
            "regimes": {},
            "long": 0,
            "short": 0,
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
    cost_cols = [c for c in ("fees_r", "slippage_r", "funding_r") if c in trades.columns]
    costs_r = trades[cost_cols].fillna(0.0).sum(axis=1).to_numpy(dtype="float64")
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
    return {
        "trades": int(r.size),
        "net_r": round(float(r.sum()), 2),
        "avg_r": round(float(r.mean()), 4) if r.size else 0.0,
        "win_rate": round(float((r > 0).mean()), 4) if r.size else 0.0,
        "profit_factor": round(float(pf), 3) if np.isfinite(pf) else None,
        "max_dd_r": round(max_dd_r, 2),
        "avg_cost_r": round(float(costs_r.mean()), 4) if r.size else 0.0,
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
    }


def run_fixed(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    risk: RiskParams,
    costs: Costs,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    strategy_params = {"pullback_window": 8, "swing_lookback": 10}
    if params:
        strategy_params.update(params)
    candidate = Candidate(FifteenMinTrade(**strategy_params), risk)
    train, test, step = timeframe_windows(timeframe)
    cfg = WalkForwardConfig(
        train_bars=train,
        test_bars=test,
        step_bars=step,
        min_train_trades=1,
        fixed_parameters=True,
    )
    result = walk_forward(
        frame,
        [candidate],
        interval=timeframe,
        costs=costs,
        perp=False,
        cfg=cfg,
    )
    return result.trades


def run_reopt(frame: pd.DataFrame, *, timeframe: str, costs: Costs) -> pd.DataFrame:
    candidates = all_candidates(["15_min_trade"])
    train, test, step = timeframe_windows(timeframe)
    cfg = WalkForwardConfig(
        train_bars=train,
        test_bars=test,
        step_bars=step,
        min_train_trades=10,
        fixed_parameters=False,
    )
    result = walk_forward(
        frame,
        candidates,
        interval=timeframe,
        costs=costs,
        perp=False,
        cfg=cfg,
    )
    return result.trades


def base_risk() -> RiskParams:
    return FifteenMinTrade.default_risk()


def build_variants(timeframe: str) -> list[tuple[str, RiskParams, Costs, dict[str, Any]]]:
    """Single-change variants plus a few combined checks.

    Every new variant is long-only on SPOT (shorts are unavailable on spot and
    funding history is absent), so deltas are against the long-only baseline.
    """
    br = base_risk()
    lo = replace(br, long_only=True)
    htf_ema, htf_slope = htf_params(timeframe)
    vol_slippage = replace(BASE_COSTS, slippage_model="atr", slippage_atr_frac=0.20)
    return [
        ("baseline_old_long_short", br, BASE_COSTS, {}),
        ("spot_long_only", lo, BASE_COSTS, {}),
        ("cost_gate_max_0.15", replace(lo, max_cost_r=0.15), BASE_COSTS, {}),
        ("min_stop_pct_0.0044", replace(lo, min_stop_pct=0.0044), BASE_COSTS, {}),
        ("min_stop_atr_1.0", replace(lo, min_stop_atr=1.0), BASE_COSTS, {}),
        ("min_hold_bars_4", replace(lo, min_hold_bars=4), BASE_COSTS, {}),
        ("min_hold_bars_8", replace(lo, min_hold_bars=8), BASE_COSTS, {}),
        (
            "trail_atr_2",
            replace(lo, signal_exit_enabled=False, trail_atr=2.0),
            BASE_COSTS,
            {},
        ),
        (
            "trail_atr_3",
            replace(lo, signal_exit_enabled=False, trail_atr=3.0),
            BASE_COSTS,
            {},
        ),
        (
            "limit_entry_timeout_8",
            replace(lo, limit_entry=True, limit_timeout_bars=8),
            BASE_COSTS,
            {},
        ),
        (
            "limit_entry_timeout_4",
            replace(lo, limit_entry=True, limit_timeout_bars=4),
            BASE_COSTS,
            {},
        ),
        ("slippage_atr_0.20", lo, vol_slippage, {}),
        (
            "regime_htf_4h_ema20",
            replace(lo, htf_ema_bars=htf_ema, htf_slope_bars=htf_slope),
            BASE_COSTS,
            {},
        ),
        ("min_vol_pct_0.002", replace(lo, min_vol_pct=0.002), BASE_COSTS, {}),
        (
            "regime_htf_plus_min_vol",
            replace(
                lo,
                htf_ema_bars=htf_ema,
                htf_slope_bars=htf_slope,
                min_vol_pct=0.002,
            ),
            BASE_COSTS,
            {},
        ),
        ("cooldown_bars_4", replace(lo, cooldown_bars=4), BASE_COSTS, {}),
        ("cooldown_bars_8", replace(lo, cooldown_bars=8), BASE_COSTS, {}),
        ("cooldown_bars_16", replace(lo, cooldown_bars=16), BASE_COSTS, {}),
        (
            "cost_gate_plus_min_hold4",
            replace(lo, max_cost_r=0.15, min_hold_bars=4),
            BASE_COSTS,
            {},
        ),
        (
            "cost_gate_plus_cooldown4",
            replace(lo, max_cost_r=0.15, cooldown_bars=4),
            BASE_COSTS,
            {},
        ),
        (
            "cost_gate_minhold4_cooldown4",
            replace(lo, max_cost_r=0.15, min_hold_bars=4, cooldown_bars=4),
            BASE_COSTS,
            {},
        ),
    ]


def fmt_metrics(metrics: dict[str, Any], *, trades_floor: int = MIN_TRADES) -> str:
    status = "OK" if metrics["trades"] >= trades_floor else "INCONCLUSIVE (<150)"
    pf = "inf" if metrics["profit_factor"] is None else f"{metrics['profit_factor']:.2f}"
    return (
        f"{metrics['trades']} | {metrics['net_r']:+.2f} | {metrics['avg_r']:+.4f} | "
        f"{metrics['win_rate'] * 100:.1f}% | {pf} | {metrics['max_dd_r']:.2f} | "
        f"{metrics['avg_cost_r']:.3f} | {metrics['folds_positive']}/{metrics['fold_count']} | {status}"
    )


def run_grid(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    risk: RiskParams,
    costs: Costs,
    pullbacks: list[int] | None = None,
    swings: list[int] | None = None,
) -> dict[str, Any]:
    pullbacks = pullbacks or [4, 8, 12]
    swings = swings or [5, 10, 20]
    cells: dict[str, Any] = {}
    for pw in pullbacks:
        for sl in swings:
            trades = run_fixed(
                frame,
                timeframe=timeframe,
                risk=risk,
                costs=costs,
                params={"pullback_window": pw, "swing_lookback": sl},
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
    # Prefer an interior cell (4 neighbours) with all neighbours having enough
    # trades and positive net R: the centre of a plateau, not an edge or peak.
    # Otherwise fall back to the best neighbour-average among eligible cells.
    interior: list[tuple[float, int, int, str]] = []
    fallback: list[tuple[float, int, int, str]] = []
    for i, pw in enumerate(pullbacks):
        for j, sl in enumerate(swings):
            cell = cells[f"{pw},{sl}"]
            if cell["trades"] < MIN_TRADES:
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
            fallback.append((avg_neigh, pw, sl, f"best neighbour-average net R ({avg_neigh:+.2f})"))
    if interior:
        score, chosen_pw, chosen_sl, reason = max(interior)
    elif fallback:
        score, chosen_pw, chosen_sl, reason = max(fallback)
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


def grid_markdown(grid: dict[str, Any], title: str) -> list[str]:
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
        f"Chosen plateau parameters: **pullback_window={grid['chosen']['pullback_window']}, "
        f"swing_lookback={grid['chosen']['swing_lookback']}** — {grid['chosen']['reason']}"
    )
    lines.append("")
    return lines


def write_markdown(
    payload: dict[str, Any],
    *,
    final_name: str,
    holdout: dict[str, Any] | None,
    final_full: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    meta = payload["meta"]
    lines.append("# 15_min_trade ablation (walk-forward, net of fees and slippage)")
    lines.append("")
    lines.append(f"- Symbol/market: {meta['market']}/{meta['symbol']} SPOT")
    lines.append(f"- 15m development window: {meta['dev_start']} -> {meta['dev_end']}")
    lines.append(
        f"- Final-timeframe ({meta['final_timeframe']}) development window: "
        f"{meta['final_dev_start']} -> {meta['final_dev_end']}"
    )
    lines.append(
        f"- Holdout (untouched until final run): {meta['final_holdout_start']} -> "
        f"{meta['final_holdout_end']}"
    )
    lines.append(
        "- Fixed parameters for single-change variants: pullback_window=8, swing_lookback=10. "
        "Original baseline re-selected parameters per fold."
    )
    lines.append(
        "- Costs: 6bp taker / 2bp maker fee, 5bp fixed slippage (0.20 ATR model for the "
        "volatility-slippage variant), funding enabled (0 because SPOT has no funding column)."
    )
    lines.append(
        "- SPOT cannot be shorted; all new variants are long-only. The original baseline and "
        "the fixed-parameter baseline are shown long+short for reference."
    )
    lines.append("")
    lines.append("## 15m variants")
    lines.append("")
    lines.append(
        "| Variant | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Pos folds | Status |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in payload["variants_15m"]:
        m = row["metrics"]
        lines.append(f"| {row['name']} | {fmt_metrics(m)} |")
    lines.append("")
    lines.append("### Per-fold net R (trades)")
    lines.append("")
    fold_header = "| Variant | " + " | ".join(
        f"F{f}" for f in range(max(len(r["metrics"]["per_fold"]) for r in payload["variants_15m"]))
    ) + " |"
    lines.append(fold_header)
    lines.append("|---|" + "---|" * (len(fold_header.split("|")) - 3))
    for row in payload["variants_15m"]:
        cells = []
        for f in row["metrics"]["per_fold"]:
            cells.append(f"{f['net_r']:+.2f} ({f['trades']})")
        lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Timeframe comparison")
    lines.append("")
    lines.append(
        "| Timeframe | Variant | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Pos folds | Status |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in payload["timeframes"]:
        lines.append(
            f"| {row['timeframe']} | {row['name']} | {fmt_metrics(row['metrics'])} |"
        )
    lines.append("")
    lines.append("## Parameter stability heatmap (fixed-parameter walk-forward)")
    lines.append("")
    lines.append("Cells are **net R (trades)** on the development window.")
    lines.append("")
    lines.extend(grid_markdown(payload["grid_15m"], "15m, long-only baseline config"))
    lines.extend(
        grid_markdown(
            payload["grid_final"],
            f"{meta['final_timeframe']}, final config ({meta['final_variant']})",
        )
    )
    lines.append(f"## Final configuration: `{final_name}`")
    lines.append("")
    if holdout is not None and final_full is not None:
        lines.append("### Final full-period walk-forward (run once after fixing parameters)")
        lines.append("")
        lines.append(
            "| Scope | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Pos folds | Status |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        lines.append(f"| Full period | {fmt_metrics(final_full)} |")
        lines.append(f"| Holdout last 90d | {fmt_metrics(holdout)} |")
        lines.append("")
        lines.append("Holdout per-fold: " + json.dumps(holdout.get("per_fold", [])))
        lines.append("Holdout exit reasons: " + json.dumps(holdout.get("exit_reasons", {})))
        lines.append("Holdout regimes: " + json.dumps(holdout.get("regimes", {})))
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
    parser.add_argument("--timeframes", nargs="+", default=["15m", "1H", "4H"])
    parser.add_argument("--final-timeframe", default="1H")
    parser.add_argument("--final-variant", default="trail_atr_2")
    args = parser.parse_args()

    frame = load_frame(ROOT / "data" / "ohlcv", "SPOT", "BTCUSDT", "15m")
    dev, holdout_frame, holdout_start_ts = split_dev_holdout(frame)

    final_tf = args.final_timeframe
    final_frame = (
        frame
        if final_tf == "15m"
        else load_frame(ROOT / "data" / "ohlcv", "SPOT", "BTCUSDT", final_tf)
    )
    final_dev, final_holdout_frame, final_holdout_start_ts = split_dev_holdout(final_frame)

    meta = {
        "market": "SPOT",
        "symbol": "BTCUSDT",
        "dev_start": str(pd.to_datetime(int(dev["ts"].iloc[0]), unit="ms", utc=True)),
        "dev_end": str(pd.to_datetime(int(dev["ts"].iloc[-1]), unit="ms", utc=True)),
        "holdout_start_15m": str(pd.to_datetime(holdout_start_ts, unit="ms", utc=True)),
        "holdout_end_15m": str(pd.to_datetime(int(frame["ts"].iloc[-1]), unit="ms", utc=True)),
        "dev_bars": int(len(dev)),
        "holdout_bars": int(len(holdout_frame)),
        "final_timeframe": final_tf,
        "final_variant": args.final_variant,
        "final_dev_start": str(pd.to_datetime(int(final_dev["ts"].iloc[0]), unit="ms", utc=True)),
        "final_dev_end": str(pd.to_datetime(int(final_dev["ts"].iloc[-1]), unit="ms", utc=True)),
        "final_holdout_start": str(
            pd.to_datetime(final_holdout_start_ts, unit="ms", utc=True)
        ),
        "final_holdout_end": str(
            pd.to_datetime(int(final_frame["ts"].iloc[-1]), unit="ms", utc=True)
        ),
        "final_dev_bars": int(len(final_dev)),
        "final_holdout_bars": int(len(final_holdout_frame)),
        "min_trades": MIN_TRADES,
    }
    print(json.dumps(meta, indent=2))

    # 15m baseline re-optimisation on the development window.
    variants_15m: list[dict[str, Any]] = []
    baseline_full_path = REPORTS / "baseline" / "SPOT_BTCUSDT_15m_trades.csv"
    if baseline_full_path.exists():
        baseline_full_trades = pd.read_csv(baseline_full_path)
        variants_15m.append(
            {
                "name": "baseline_full_reopt_original",
                "metrics": summarize(baseline_full_trades),
            }
        )
    reopt_trades = run_reopt(dev, timeframe="15m", costs=BASE_COSTS)
    variants_15m.append({"name": "baseline_dev_reopt", "metrics": summarize(reopt_trades)})
    for name, risk, costs, params in build_variants("15m"):
        trades = run_fixed(dev, timeframe="15m", risk=risk, costs=costs, params=params)
        metrics = summarize(trades)
        variants_15m.append({"name": name, "metrics": metrics})
        print(f"15m {name:34s} {fmt_metrics(metrics)}")

    # Timeframe comparison for the core variants.
    timeframes_rows: list[dict[str, Any]] = []
    for tf in args.timeframes:
        if tf == "15m":
            tf_frame = dev
        else:
            tf_frame = load_frame(ROOT / "data" / "ohlcv", "SPOT", "BTCUSDT", tf)
            tf_frame = tf_frame[
                tf_frame["ts"] < int(tf_frame["ts"].max()) - HOLDOUT_DAYS * 86_400_000
            ].reset_index(drop=True)
        for name, risk, costs, params in build_variants(tf):
            if name in {
                "baseline_old_long_short",
                "spot_long_only",
                "cost_gate_max_0.15",
                "min_hold_bars_4",
                "trail_atr_2",
                "trail_atr_3",
                "limit_entry_timeout_8",
                "cooldown_bars_4",
                "regime_htf_4h_ema20",
            }:
                trades = run_fixed(tf_frame, timeframe=tf, risk=risk, costs=costs, params=params)
                metrics = summarize(trades)
                timeframes_rows.append({"timeframe": tf, "name": name, "metrics": metrics})
                print(f"{tf:3s} {name:28s} {fmt_metrics(metrics)}")

    # 15m grid for reference under the long-only baseline config.
    grid_15m = run_grid(
        dev,
        timeframe="15m",
        risk=replace(base_risk(), long_only=True),
        costs=BASE_COSTS,
    )
    # Grid on the final timeframe under the final feature configuration.
    final_variant = next(
        v for v in build_variants(final_tf) if v[0] == args.final_variant
    )
    _, final_risk, final_costs, _ = final_variant
    grid_final = run_grid(
        final_dev,
        timeframe=final_tf,
        risk=final_risk,
        costs=final_costs,
    )
    chosen_pw = grid_final["chosen"]["pullback_window"]
    chosen_sl = grid_final["chosen"]["swing_lookback"]
    print("grid_15m", json.dumps(grid_15m, indent=2))
    print("grid_final", json.dumps(grid_final, indent=2))

    # Final walk-forward with the chosen plateau parameters, fixed.
    final_name = (
        f"{final_tf}:{args.final_variant}"
        f"[pullback_window={chosen_pw},swing_lookback={chosen_sl}]"
    )
    final_full_metrics = None
    holdout_metrics = None
    final_trades = None
    if args.with_holdout:
        final_trades = run_fixed(
            final_frame,
            timeframe=final_tf,
            risk=final_risk,
            costs=final_costs,
            params={"pullback_window": chosen_pw, "swing_lookback": chosen_sl},
        )
        final_full_metrics = summarize(final_trades)
        holdout_trades = final_trades[
            final_trades["entry_ts"] >= final_holdout_start_ts
        ].copy()
        holdout_metrics = summarize(holdout_trades)
        final_trades.to_csv(REPORTS / "final_trades.csv", index=False)
        print("FINAL FULL", fmt_metrics(final_full_metrics))
        print("FINAL HOLDOUT", fmt_metrics(holdout_metrics))

    payload: dict[str, Any] = {
        "meta": meta,
        "variants_15m": variants_15m,
        "timeframes": timeframes_rows,
        "grid_15m": grid_15m,
        "grid_final": grid_final,
        "final_name": final_name,
        "final_full": final_full_metrics,
        "final_holdout": holdout_metrics,
    }
    (REPORTS / "ablation_data.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    md = write_markdown(
        payload,
        final_name=final_name,
        holdout=holdout_metrics,
        final_full=final_full_metrics,
    )
    (REPORTS / "ablation.md").write_text(md, encoding="utf-8")
    print("wrote", REPORTS / "ablation.md", REPORTS / "ablation_data.json")


if __name__ == "__main__":
    main()
