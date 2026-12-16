"""Ablation of the 15m S/R strategy components on the development period.

Runs the fixed-parameter rolling walk-forward (train 365d / test 180d / step
180d, 11 folds) for:
* baseline S/R engine (all setups, market entry, no filters),
* one component added at a time (strength filter, cost gate, limit entries,
  partial/trailing exits, setup isolation, regime/HTF/vol filters, cooldown,
  daily trade cap, funding avoidance, wider structural stops),
* the k_ATR x min_rr grid around the final candidate.

Costs: Bitget USDT-M standard (maker 2 bps, taker 6 bps), ATR slippage 0.10
(2x on stop legs), real 8h funding. All results are out-of-sample within the
development period (the 6-month holdout is never touched here).

Writes reports/ablation.md, reports/ablation_sr.json, reports/sr_grid_k_rr.csv.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs
from bot.features.sr_levels import SRConfig
from bot.strategies.base import RiskParams
from bot.strategies.sr_perp import SRPerpStrategy
from bot.validation.sr_research import (
    attach_funding,
    build_feature_frame,
    load_funding,
    split_dev_holdout,
    summarize_trades,
    walk_forward_fixed,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

SR_CFG = SRConfig(left=5, right=5, tol_atr=0.75, use_htf=True, use_prev_levels=True)
COSTS = Costs(
    taker_fee_bps=6.0,
    maker_fee_bps=2.0,
    use_maker_fee=False,
    slippage_bps=0.0,
    funding_enabled=True,
    slippage_model="atr",
    slippage_atr_frac=0.10,
)
BASE_RISK = RiskParams(
    atr_n=14,
    stop_atr=2.0,
    take_profit_atr=0.0,
    max_holding_bars=192,
    signal_exit_enabled=False,
    limit_entry=False,
    limit_require_through=True,
    limit_cancel_on_signal_gone=False,
    stop_floor_atr=2.0,
    stop_slippage_mult=2.0,
    leverage=10.0,
    risk_per_trade=0.01,
)
BASE_STRAT = dict(
    setup_mode="all",
    direction_mode="both",
    min_rr=2.0,
    k_atr=2.0,
    buffer_atr=0.25,
    min_zone_strength=0.0,
    min_target_strength=0.0,
    entry_edge="near",
    min_wick_atr=0.0,
    breakout_buffer_atr=0.5,
    expansion_mult=1.2,
    retest_window_bars=16,
    retest_tol_atr=0.1,
    limit_offset_atr=0.05,
    min_vol_pct=0.0,
    min_adx=0.0,
    max_adx=0.0,
    regime_mode="all",
    htf_bias_filter="none",
    avoid_funding_bars=0,
    n_levels=3,
    sweep_wick_atr=0.0,
)
TRAIN_BARS = 365 * 96
TEST_BARS = 180 * 96
STEP_BARS = 180 * 96

STRENGTH2 = {"min_zone_strength": 2.0, "min_target_strength": 1.0}
BOUNCE2 = {"setup_mode": "bounce", "min_zone_strength": 2.0, "min_target_strength": 1.0}
LIMIT = {"limit_entry": True, "limit_timeout_bars": 8}
GATE = {"max_cost_r": 0.15}


def run_variant(
    feats: pd.DataFrame,
    strat_delta: dict,
    risk_delta: dict,
) -> dict:
    strat = dict(BASE_STRAT)
    strat.update(strat_delta)
    risk = replace(BASE_RISK, **risk_delta)
    out = walk_forward_fixed(
        feats,
        SRPerpStrategy(**strat),
        risk,
        costs=COSTS,
        train_bars=TRAIN_BARS,
        test_bars=TEST_BARS,
        step_bars=STEP_BARS,
    )
    m = summarize_trades(out.trades, folds=out.folds)
    gross = float(out.trades["gross_r"].mean()) if not out.trades.empty else 0.0
    fold_nets = [round(f.net_r, 2) for f in out.folds]
    return {
        "trades": m["trades"],
        "net_r": m["net_r"],
        "avg_r": m["avg_r"],
        "gross_r": gross,
        "win_rate": m["win_rate"],
        "profit_factor": m["profit_factor"],
        "max_dd_r": m["max_dd_r"],
        "positive_folds": m["positive_folds"],
        "fold_count": m["fold_count"],
        "fold_net_r": fold_nets,
        "avg_cost_r": m["avg_cost_r"],
        "avg_fees_r": m["avg_fees_r"],
        "avg_slippage_r": m["avg_slippage_r"],
        "avg_funding_r": m["avg_funding_r"],
        "t_stat": m["t_stat"],
        "top5_removed_avg_r": m["top5_removed_avg_r"],
        "status": "ok" if m["trades"] >= 300 else "inconclusive (<300 trades)",
    }


def main() -> None:
    frame = pd.read_parquet(ROOT / "data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet").reset_index(drop=True)
    funding = load_funding(ROOT / "data/funding/BTCUSDT_8h.parquet")
    frame = attach_funding(frame, funding)
    dev, _ = split_dev_holdout(frame)
    feats = build_feature_frame(dev, SR_CFG)
    vol_q40 = float(feats["atr_pct"].quantile(0.4))
    vol_q60 = float(feats["atr_pct"].quantile(0.6))

    variants: list[tuple[str, str, dict, dict]] = [
        ("baseline_market", "S/R engine baseline: all setups, market entry, no filters", {}, {}),
        ("strength_filter_s2", "Strength filter: zone >= 2.0, target >= 1.0", STRENGTH2, {}),
        ("strength_filter_s4", "Bounce with zone strength >= 4.0", {"setup_mode": "bounce", "min_zone_strength": 4.0, "min_target_strength": 1.0}, {}),
        ("strength_filter_s8", "Bounce with zone strength >= 8.0", {"setup_mode": "bounce", "min_zone_strength": 8.0, "min_target_strength": 1.0}, {}),
        ("cost_gate_010", "Cost gate max_cost_r 0.10 (bounce/sweep/breakout, s2)", STRENGTH2, {"max_cost_r": 0.10}),
        ("cost_gate_015", "Cost gate max_cost_r 0.15 (all setups, s2)", STRENGTH2, {"max_cost_r": 0.15}),
        ("cost_gate_020", "Cost gate max_cost_r 0.20 (all setups, s2)", STRENGTH2, {"max_cost_r": 0.20}),
        ("limit_entry_8", "Limit entry at zone edge, 8-bar timeout (all setups, s2)", STRENGTH2, LIMIT),
        ("limit_plus_gate", "Limit entry + cost gate 0.15 (all setups, s2)", STRENGTH2, {**LIMIT, **GATE}),
        ("partial_trail", "Partial 50% at 1R + breakeven + 2 ATR trail (all setups, s2)", STRENGTH2, {"partial_exit_r": 1.0, "partial_exit_fraction": 0.5, "trail_atr": 2.0}),
        ("trail_only_2atr", "2 ATR chandelier trail only (all setups, s2)", STRENGTH2, {"trail_atr": 2.0}),
        ("combo_core", "Limit + gate + partial/trail (all setups, s2)", STRENGTH2, {**LIMIT, **GATE, "partial_exit_r": 1.0, "partial_exit_fraction": 0.5, "trail_atr": 2.0}),
        ("setup_bounce", "Bounce setup only (s2, market)", BOUNCE2, {}),
        ("setup_sweep", "Sweep setup only (s2, market)", {"setup_mode": "sweep", "min_zone_strength": 2.0, "min_target_strength": 1.0}, {}),
        ("setup_breakout", "Breakout-retest setup only (s2, market)", {"setup_mode": "breakout", "min_zone_strength": 2.0, "min_target_strength": 1.0}, {}),
        ("regime_range", "Bounce s2 + range regime filter", {**BOUNCE2, "regime_mode": "range"}, {}),
        ("regime_trend", "Bounce s2 + trend regime filter", {**BOUNCE2, "regime_mode": "trend"}, {}),
        ("htf_bias_1h", "Bounce s2 + 1H EMA bias filter", {**BOUNCE2, "htf_bias_filter": "1h"}, {}),
        ("htf_bias_4h", "Bounce s2 + 4H EMA bias filter", {**BOUNCE2, "htf_bias_filter": "4h"}, {}),
        ("vol_floor_q40", "Bounce s2 + ATR% floor at dev 40th percentile", {**BOUNCE2, "min_vol_pct": vol_q40}, {}),
        ("vol_floor_q60", "Bounce s2 + ATR% floor at dev 60th percentile", {**BOUNCE2, "min_vol_pct": vol_q60}, {}),
        ("cooldown_4", "Bounce s2 + 4-bar cooldown after exit (market)", BOUNCE2, {"cooldown_bars": 4}),
        ("max_trades_day_3", "Bounce s2 + max 3 trades per UTC day (market)", BOUNCE2, {"max_trades_per_day": 3}),
        ("avoid_funding_2", "Bounce s2 + skip entries within 2 bars of 00/08/16 UTC funding", {**BOUNCE2, "avoid_funding_bars": 2}, {}),
        (
            "final_candidate",
            "Final candidate: bounce s2 + limit + gate 0.15 + wide stop k=3.5",
            {**BOUNCE2, "k_atr": 3.5},
            {**LIMIT, **GATE, "stop_floor_atr": 3.5},
        ),
    ]

    results: dict[str, dict] = {}
    for name, desc, strat_delta, risk_delta in variants:
        res = run_variant(feats, strat_delta, risk_delta)
        res["description"] = desc
        results[name] = res
        print(f"{name:22s} n={res['trades']:4d} avg={res['avg_r']:+.3f} gross={res['gross_r']:+.3f} pf={res['profit_factor']:.2f} posf={res['positive_folds']}/{res['fold_count']} cost={res['avg_cost_r']:.3f}", flush=True)

    # k_ATR x min_rr grid for bounce s2 + limit + gate 0.15
    grid_rows = []
    for k in (1.5, 2.0, 2.5, 3.0, 3.5):
        for rr in (1.5, 2.0, 2.5, 3.0):
            res = run_variant(
                feats,
                {**BOUNCE2, "k_atr": k, "min_rr": rr},
                {**LIMIT, **GATE, "stop_floor_atr": k},
            )
            grid_rows.append(
                {
                    "k_atr": k,
                    "min_rr": rr,
                    "trades": res["trades"],
                    "net_r": res["net_r"],
                    "avg_r": res["avg_r"],
                    "pf": res["profit_factor"],
                    "positive_folds": res["positive_folds"],
                }
            )
            print(f"grid k={k} rr={rr} n={res['trades']} avg={res['avg_r']:+.3f}", flush=True)
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(REPORTS / "sr_grid_k_rr.csv", index=False)

    (REPORTS / "ablation_sr.json").write_text(
        json.dumps({"variants": results, "grid_k_rr": grid_rows}, indent=2, default=str),
        encoding="utf-8",
    )

    def fmt(value: float, spec: str = ".3f") -> str:
        return format(value, spec)

    header = [
        "variant",
        "description",
        "trades",
        "net R",
        "avg R",
        "gross R",
        "win rate",
        "PF",
        "max DD R",
        "pos folds",
        "fees R",
        "slippage R",
        "funding R",
        "avg cost R",
        "t-stat",
        "avg R ex-top-5",
        "fold net R",
        "status",
    ]
    lines = [
        "# S/R strategy ablation (development walk-forward)",
        "",
        "Fixed-parameter rolling walk-forward on the development period (2020-01-01 to 6 months before the end of the downloaded data; 11 folds of 180 days, train 365 days). Entries only in test windows. Costs: Bitget USDT-M standard (maker 2 bps, taker 6 bps), ATR slippage 0.10 (2x on stop exits), 8h funding from the historical series, leverage/liquidation diagnostics at 10x. The 6-month holdout is not used here.",
        "",
        "## Variants vs baseline",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for name, _desc, _sd, _rd in variants:
        r = results[name]
        fold_str = ", ".join(f"{v:+.1f}" for v in r["fold_net_r"])
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    r["description"],
                    str(r["trades"]),
                    f"{r['net_r']:.1f}",
                    f"{r['avg_r']:+.3f}",
                    f"{r['gross_r']:+.3f}",
                    f"{r['win_rate'] * 100:.1f}%",
                    "inf" if not np.isfinite(r["profit_factor"]) else f"{r['profit_factor']:.2f}",
                    f"{r['max_dd_r']:.1f}",
                    f"{r['positive_folds']}/{r['fold_count']}",
                    f"{r['avg_fees_r']:.3f}",
                    f"{r['avg_slippage_r']:.3f}",
                    f"{r['avg_funding_r']:.3f}",
                    f"{r['avg_cost_r']:.3f}",
                    f"{r['t_stat']:.2f}",
                    f"{r['top5_removed_avg_r']:+.3f}",
                    fold_str,
                    r["status"],
                ]
            )
            + " |"
        )

    # Heatmap tables for k_ATR x min_rr
    lines += [
        "",
        "## k_ATR x min_rr grid (bounce s2 + limit entry + cost gate 0.15)",
        "",
        "Net R (trade count) per cell. `stop_floor_atr = k_ATR`; `min_rr` is the minimum target reward/risk.",
        "",
        "| k_ATR \\ min_rr | 1.5 | 2.0 | 2.5 | 3.0 |",
        "|---|---|---|---|---|",
    ]
    for k in (1.5, 2.0, 2.5, 3.0, 3.5):
        cells = []
        for rr in (1.5, 2.0, 2.5, 3.0):
            row = grid_df[(grid_df["k_atr"] == k) & (grid_df["min_rr"] == rr)].iloc[0]
            cells.append(f"{row['net_r']:.1f} ({int(row['trades'])})")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Engine parameter grid (left/right x tolerance)",
        "",
        "Net R (trade count) per cell from `scripts/sr_engine_grid.py` (bounce s2 + limit + gate 0.15, k_ATR 2.0), saved to `reports/sr_grid_lr_tol.csv`.",
        "",
    ]
    lr_path = REPORTS / "sr_grid_lr_tol.csv"
    if lr_path.exists():
        lr_df = pd.read_csv(lr_path)
        lines += [
            "| left/right \\ tol ATR | 0.5 | 0.75 | 1.0 |",
            "|---|---|---|---|",
        ]
        for lr in sorted(lr_df["left_right"].unique()):
            cells = []
            for tol in (0.5, 0.75, 1.0):
                sub = lr_df[(lr_df["left_right"] == lr) & (lr_df["tol_atr"] == tol)]
                if sub.empty:
                    cells.append("-")
                else:
                    row = sub.iloc[0]
                    cells.append(f"{row['net_r']:.1f} ({int(row['trades'])})")
            lines.append(f"| {int(lr)} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += [
        "",
        "## Level family incremental value",
        "",
        "See `reports/level_families.md` (generated by `scripts/sr_level_families.py`).",
        "",
        "## Reading the ablation",
        "",
        "- The baseline market-entry S/R engine has negative gross expectancy before costs and loses about 0.30R/trade after costs; 0 of 11 folds are positive.",
        "- The strength filter, regime/HTF/vol filters, partial/trailing exits, cooldown, daily cap and funding avoidance do not create a positive edge. Wider structural stops (k=3.5) and the 0.15R cost gate plus limit entries reduce costs to about 0.11R and bring gross expectancy to roughly zero, but net expectancy stays negative.",
        "- Limit entries fill about two thirds of placed orders and improve expectancy versus market entries on the same rules; the remaining adverse selection and fees keep the result below zero.",
        "- The final candidate (`final_candidate`) is the least-negative configuration with a meaningful sample on dev, but it still fails the acceptance criteria; the holdout is reported in `reports/final_strategy.md`.",
        "",
    ]
    (REPORTS / "ablation.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote ablation.md", flush=True)


if __name__ == "__main__":
    main()
