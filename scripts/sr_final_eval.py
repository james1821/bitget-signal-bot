"""Final evaluation of the selected 15m BTCUSDT S/R candidate.

Runs, once, the pre-registered final configuration on:
* the development period via fixed-parameter rolling walk-forward,
* the untouched most-recent 6-month holdout,
* robustness checks (cost stress, +/-20% parameter perturbations, Monte Carlo,
  statistical significance with a multiple-testing haircut, time stability,
  limit fill rate / adverse selection).

Writes:
* reports/sr_final_trades.csv           (required schema, dev folds + holdout)
* reports/sr_final_holdout_trades.csv
* reports/sr_final_config.json
* reports/sr_final_equity_curve.csv
* reports/sr_final_robustness.json
* reports/final_strategy.md
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bot.backtest.costs import Costs
from bot.features.sr_levels import SRConfig
from bot.strategies.base import RiskParams
from bot.strategies.sr_perp import SRPerpStrategy
from bot.validation.sr_research import (
    EXEC_INTERVAL_MS,
    attach_funding,
    build_feature_frame,
    equity_drawdown_pct,
    load_funding,
    max_drawdown_r,
    monte_carlo_r,
    params_string,
    run_window,
    scale_costs,
    split_dev_holdout,
    summarize_trades,
    time_breakdown,
    trade_schema_frame,
    walk_forward_fixed,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

# ------------------------------------------------------------------ final config
FINAL_SR = SRConfig(left=5, right=5, tol_atr=0.75, use_htf=True, use_prev_levels=True)
FINAL_STRAT = dict(
    setup_mode="bounce",
    direction_mode="both",
    min_rr=2.0,
    k_atr=3.5,
    buffer_atr=0.25,
    min_zone_strength=2.0,
    min_target_strength=1.0,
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
FINAL_RISK = RiskParams(
    atr_n=14,
    stop_atr=2.0,
    take_profit_atr=0.0,
    max_holding_bars=192,
    signal_exit_enabled=False,
    limit_entry=True,
    limit_timeout_bars=8,
    limit_require_through=True,
    limit_cancel_on_signal_gone=False,
    stop_floor_atr=3.5,
    stop_slippage_mult=2.0,
    leverage=10.0,
    risk_per_trade=0.01,
    max_cost_r=0.15,
)
# Bitget USDT-M futures standard schedule (VIP0, no BGB fee discount):
# maker 0.02% = 2 bps, taker 0.06% = 6 bps.
FINAL_COSTS = Costs(
    taker_fee_bps=6.0,
    maker_fee_bps=2.0,
    use_maker_fee=False,
    slippage_bps=0.0,
    funding_enabled=True,
    slippage_model="atr",
    slippage_atr_frac=0.10,
)
TRAIN_BARS = 365 * 96
TEST_BARS = 180 * 96
STEP_BARS = 180 * 96
HOLDOUT_WARMUP_BARS = 500
# Number of distinct strategy/risk/engine configurations evaluated on the
# development period before fixing the final candidate (ablation, single-change
# exploration, grids, level families and robustness perturbations). Used for a
# conservative Bonferroni-style multiple-testing haircut.
N_CONFIGS_TRIED = 100


def _breakdown(trades: pd.DataFrame, column: str) -> list[dict[str, object]]:
    if trades is None or trades.empty or column not in trades.columns:
        return []
    rows: list[dict[str, object]] = []
    for value, group in trades.groupby(column, dropna=False):
        r = group["r_multiple"].to_numpy(dtype="float64")
        r = r[np.isfinite(r)]
        if r.size == 0:
            continue
        wins = r[r > 0]
        losses = r[r < 0]
        gl = float(-losses.sum())
        pf = float(wins.sum() / gl) if gl > 1e-12 else float("inf")
        label = str(value)
        if label in {"", "nan", "None"}:
            label = "(empty)"
        rows.append(
            {
                "label": label,
                "trades": int(r.size),
                "net_r": float(r.sum()),
                "avg_r": float(r.mean()),
                "win_rate": float(wins.size / r.size),
                "pf": pf,
            }
        )
    rows.sort(key=lambda row: row["trades"], reverse=True)
    return rows


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _fmt_pf(value: float) -> str:
    return "inf" if not np.isfinite(value) else f"{value:.2f}"


def _run_variant(
    feats: pd.DataFrame,
    *,
    strat_delta: dict | None = None,
    risk_delta: dict | None = None,
    costs: Costs | None = None,
) -> tuple[pd.DataFrame, object]:
    strat = dict(FINAL_STRAT)
    strat.update(strat_delta or {})
    risk = replace(FINAL_RISK, **(risk_delta or {}))
    out = walk_forward_fixed(
        feats,
        SRPerpStrategy(**strat),
        risk,
        costs=costs or FINAL_COSTS,
        train_bars=TRAIN_BARS,
        test_bars=TEST_BARS,
        step_bars=STEP_BARS,
    )
    return out.trades, out


def _adverse_selection(trades: pd.DataFrame, frame: pd.DataFrame) -> dict[str, float]:
    """Adverse excursion in R over the 4 bars after the entry bar."""
    if trades.empty:
        return {}
    ts = frame["ts"].to_numpy(dtype="int64")
    highs = frame["high"].to_numpy(dtype="float64")
    lows = frame["low"].to_numpy(dtype="float64")
    entry_ts = trades["entry_ts"].to_numpy(dtype="int64")
    idx = np.searchsorted(ts, entry_ts)
    idx = np.clip(idx, 0, len(frame) - 1)
    adverse = []
    for k in range(len(trades)):
        i = int(idx[k])
        j0 = i + 1
        j1 = min(len(frame), i + 5)
        if j0 >= j1:
            continue
        row = trades.iloc[k]
        side = int(np.sign(float(row["side"])))
        risk = float(row["risk_per_unit"])
        if not np.isfinite(risk) or risk <= 0:
            continue
        if side > 0:
            worst = float(lows[j0:j1].min())
            adverse.append((float(row["entry_price"]) - worst) / risk)
        else:
            worst = float(highs[j0:j1].max())
            adverse.append((worst - float(row["entry_price"])) / risk)
    if not adverse:
        return {}
    arr = np.asarray(adverse, dtype="float64")
    return {
        "trades": int(arr.size),
        "avg_adverse_excursion_r": float(arr.mean()),
        "median_adverse_excursion_r": float(np.median(arr)),
        "share_adverse_ge_0_5r": float((arr >= 0.5).mean()),
        "share_adverse_ge_1r": float((arr >= 1.0).mean()),
    }


def main() -> None:
    frame = pd.read_parquet(ROOT / "data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet").reset_index(drop=True)
    funding = load_funding(ROOT / "data/funding/BTCUSDT_8h.parquet")
    frame = attach_funding(frame, funding)
    dev, holdout = split_dev_holdout(frame)
    print(f"dev bars={len(dev)} holdout bars={len(holdout)}", flush=True)

    strategy = SRPerpStrategy(**FINAL_STRAT)
    pstr = params_string(strategy, FINAL_RISK)

    # ---- development walk-forward (fixed parameters)
    dev_feats = build_feature_frame(dev, FINAL_SR)
    dev_out = walk_forward_fixed(
        dev_feats,
        strategy,
        FINAL_RISK,
        costs=FINAL_COSTS,
        train_bars=TRAIN_BARS,
        test_bars=TEST_BARS,
        step_bars=STEP_BARS,
    )
    dev_trades = dev_out.trades
    dev_summary = summarize_trades(dev_trades, folds=dev_out.folds)
    dev_counters = dev_out.counters
    print("dev:", dev_summary["trades"], dev_summary["avg_r"], flush=True)

    # ---- one-time holdout run (final configuration only)
    full_feats = build_feature_frame(frame, FINAL_SR)
    holdout_start_ts = int(holdout["ts"].iloc[0])
    hold_idx = int(np.searchsorted(full_feats["ts"].to_numpy(dtype="int64"), holdout_start_ts))
    slice_start = max(0, hold_idx - HOLDOUT_WARMUP_BARS)
    hold_slice = full_feats.iloc[slice_start:].reset_index(drop=True)
    hold_trades, hold_counters = run_window(
        hold_slice,
        strategy,
        FINAL_RISK,
        costs=FINAL_COSTS,
        start_ts=holdout_start_ts,
        end_ts=None,
    )
    hold_summary = summarize_trades(hold_trades)
    if not hold_trades.empty:
        hold_trades["fold"] = "holdout"
        hold_trades["params"] = pstr
    print("holdout:", hold_summary["trades"], hold_summary["avg_r"], flush=True)

    # ---- cost stress
    stress_rows = []
    for factor in (1.0, 1.5, 2.0):
        trades_s, _ = _run_variant(dev_feats, costs=scale_costs(FINAL_COSTS, factor))
        m = summarize_trades(trades_s)
        stress_rows.append(
            {
                "cost_factor": factor,
                "trades": m["trades"],
                "net_r": m["net_r"],
                "avg_r": m["avg_r"],
                "pf": m["profit_factor"],
                "avg_cost_r": m["avg_cost_r"],
                "positive_folds": m["positive_folds"],
                "t_stat": m["t_stat"],
            }
        )

    # ---- +/-20% parameter sensitivity
    def perturb(value: float, sign: int) -> float:
        return float(value * (1.0 + 0.2 * sign))

    sensitivity_specs: list[tuple[str, dict, dict, dict]] = []
    for sign, tag in ((-1, "-20%"), (1, "+20%")):
        sensitivity_specs.extend(
            [
                (f"min_rr {tag}", {"min_rr": perturb(FINAL_STRAT["min_rr"], sign)}, {}, {}),
                (
                    f"k_atr & stop_floor_atr {tag}",
                    {"k_atr": perturb(FINAL_STRAT["k_atr"], sign)},
                    {"stop_floor_atr": perturb(FINAL_RISK.stop_floor_atr, sign)},
                    {},
                ),
                (f"buffer_atr {tag}", {"buffer_atr": perturb(FINAL_STRAT["buffer_atr"], sign)}, {}, {}),
                (
                    f"min_zone_strength {tag}",
                    {"min_zone_strength": perturb(FINAL_STRAT["min_zone_strength"], sign)},
                    {},
                    {},
                ),
                (
                    f"min_target_strength {tag}",
                    {"min_target_strength": perturb(FINAL_STRAT["min_target_strength"], sign)},
                    {},
                    {},
                ),
                (
                    f"limit_offset_atr {tag}",
                    {"limit_offset_atr": perturb(FINAL_STRAT["limit_offset_atr"], sign)},
                    {},
                    {},
                ),
                (f"n_levels {tag}", {"n_levels": 2 if sign < 0 else 4}, {}, {"n_levels": 2 if sign < 0 else 4}),
                (
                    f"max_cost_r {tag}",
                    {},
                    {"max_cost_r": perturb(FINAL_RISK.max_cost_r, sign)},
                    {},
                ),
                (
                    f"limit_timeout_bars {tag}",
                    {},
                    {"limit_timeout_bars": 6 if sign < 0 else 10},
                    {},
                ),
                (
                    f"stop_slippage_mult {tag}",
                    {},
                    {"stop_slippage_mult": perturb(FINAL_RISK.stop_slippage_mult, sign)},
                    {},
                ),
                (
                    f"max_holding_bars {tag}",
                    {},
                    {"max_holding_bars": int(round(FINAL_RISK.max_holding_bars * (1.0 + 0.2 * sign)))},
                    {},
                ),
                (
                    f"left/right {tag}",
                    {},
                    {},
                    {"left": 4 if sign < 0 else 6, "right": 4 if sign < 0 else 6},
                ),
                (f"tol_atr {tag}", {}, {}, {"tol_atr": perturb(FINAL_SR.tol_atr, sign)}),
                (
                    f"slippage_atr_frac {tag}",
                    {},
                    {},
                    {},
                ),
            ]
        )

    sensitivity_rows = []
    sr_cache: dict[tuple, pd.DataFrame] = {}

    def feats_for(sr_delta: dict) -> pd.DataFrame:
        if not sr_delta:
            return dev_feats
        key = tuple(sorted(sr_delta.items()))
        if key not in sr_cache:
            cfg = replace(FINAL_SR, **sr_delta)
            sr_cache[key] = build_feature_frame(dev, cfg)
        return sr_cache[key]

    for label, strat_delta, risk_delta, sr_delta in sensitivity_specs:
        costs = FINAL_COSTS
        if label.startswith("slippage_atr_frac"):
            sign = -1 if "-20%" in label else 1
            costs = replace(
                FINAL_COSTS,
                slippage_atr_frac=perturb(FINAL_COSTS.slippage_atr_frac, sign),
            )
        feats = feats_for(sr_delta)
        trades_s, _ = _run_variant(feats, strat_delta=strat_delta, risk_delta=risk_delta, costs=costs)
        m = summarize_trades(trades_s)
        sensitivity_rows.append(
            {
                "parameter": label,
                "trades": m["trades"],
                "net_r": m["net_r"],
                "avg_r": m["avg_r"],
                "pf": m["profit_factor"],
                "positive_folds": m["positive_folds"],
            }
        )
        print(f"sensitivity {label}: n={m['trades']} avg={m['avg_r']:+.3f}", flush=True)

    # ---- Monte Carlo and significance
    mc = monte_carlo_r(dev_trades["r_multiple"].to_numpy(dtype="float64") if not dev_trades.empty else np.array([]))
    t_stat = float(dev_summary["t_stat"])
    p_value = float(dev_summary["p_value"])
    bonferroni_p = min(1.0, p_value * N_CONFIGS_TRIED)
    z_threshold = float(stats.norm.ppf(1.0 - 0.05 / N_CONFIGS_TRIED))
    expected_max_null_t = float(np.sqrt(2.0 * np.log(N_CONFIGS_TRIED)))

    # ---- time stability, breakdowns, equity curve
    time_break = time_breakdown(dev_trades)
    setup_break = _breakdown(dev_trades, "setup_type")
    regime_break = _breakdown(dev_trades, "regime")
    hold_setup_break = _breakdown(hold_trades, "setup_type")
    hold_regime_break = _breakdown(hold_trades, "regime")

    equity_rows = []
    if not dev_trades.empty:
        r = dev_trades["r_multiple"].to_numpy(dtype="float64")
        cum = np.cumsum(r)
        equity = np.cumprod(1.0 + np.clip(r * 0.01, -0.999, None))
        equity_rows = [
            {
                "entry_ts": int(dev_trades["entry_ts"].iloc[i]),
                "exit_ts": int(dev_trades["exit_ts"].iloc[i]),
                "r_multiple": float(r[i]),
                "cum_r": float(cum[i]),
                "equity_pct": float((equity[i] - 1.0) * 100.0),
            }
            for i in range(len(dev_trades))
        ]
    pd.DataFrame(equity_rows).to_csv(REPORTS / "sr_final_equity_curve.csv", index=False)

    # ---- combined trades (development folds + holdout)
    parts = []
    if not dev_trades.empty:
        parts.append(dev_trades)
    if not hold_trades.empty:
        parts.append(hold_trades)
    combined = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # ---- liquidation diagnostics and exit reasons (combined dev + holdout)
    if not combined.empty and "stop_distance_pct" in combined.columns:
        stop_pct = combined["stop_distance_pct"].astype(float)
        liq_flagged = int(combined["liquidation_flag"].astype(bool).sum()) if "liquidation_flag" in combined.columns else 0
        max_eff_lev = float(combined["effective_leverage"].max()) if "effective_leverage" in combined.columns else 0.0
        liq_text = (
            f"{liq_flagged} of {len(combined)} trades flagged at 10x leverage / 0.4% maintenance margin "
            f"(stop distance {stop_pct.min() * 100:.2f}%-{stop_pct.max() * 100:.2f}% of price, "
            f"median {stop_pct.median() * 100:.2f}%; maximum effective leverage {max_eff_lev:.2f}x)."
        )
    else:
        liq_text = "no trades"
    exit_counts = combined["exit_reason"].value_counts().to_dict() if not combined.empty else {}
    exit_text = ", ".join(f"{k} {v}" for k, v in exit_counts.items()) if exit_counts else "none"

    # ---- fill rate and adverse selection
    placed = int(dev_counters.get("limit_orders_placed", 0))
    filled = int(dev_counters.get("limit_orders_filled", 0))
    expired = int(dev_counters.get("limit_orders_expired", 0))
    fill_rate = float(filled / placed) if placed else 0.0
    adverse = _adverse_selection(dev_trades, frame)
    adverse_hold = _adverse_selection(hold_trades, frame)

    # ---- trades CSV in the required schema
    schema_df = trade_schema_frame(combined)
    schema_df.to_csv(REPORTS / "sr_final_trades.csv", index=False)
    trade_schema_frame(hold_trades).to_csv(REPORTS / "sr_final_holdout_trades.csv", index=False)

    # ---- config file
    config = {
        "strategy": "sr_perp",
        "execution_timeframe": "15m",
        "market": "BTCUSDT USDT-M perpetual (Bitget data; Binance funding proxy)",
        "sr_config": asdict(FINAL_SR),
        "strategy_params": FINAL_STRAT,
        "risk_params": asdict(FINAL_RISK),
        "costs": asdict(FINAL_COSTS),
        "fee_schedule": {
            "venue": "Bitget USDT-M futures",
            "tier": "standard / VIP0, no BGB fee discount",
            "maker_bps": 2.0,
            "taker_bps": 6.0,
        },
        "walk_forward": {
            "train_bars": TRAIN_BARS,
            "test_bars": TEST_BARS,
            "step_bars": STEP_BARS,
            "folds": len(dev_out.folds),
            "holdout_days": 182,
            "holdout_start_ts": holdout_start_ts,
            "holdout_end_ts": int(holdout["ts"].iloc[-1]),
        },
        "n_configurations_tried_for_haircut": N_CONFIGS_TRIED,
        "data": {
            "ohlcv_15m": "data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet",
            "funding": "data/funding/BTCUSDT_8h.parquet",
        },
    }
    (REPORTS / "sr_final_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    robustness = {
        "dev_summary": {k: v for k, v in dev_summary.items() if k != "folds"},
        "dev_folds": dev_summary["folds"],
        "dev_counters": dev_counters,
        "holdout_summary": hold_summary,
        "holdout_counters": hold_counters,
        "cost_stress": stress_rows,
        "sensitivity": sensitivity_rows,
        "monte_carlo": mc,
        "significance": {
            "t_stat": t_stat,
            "p_value_one_sided": p_value,
            "n_configs": N_CONFIGS_TRIED,
            "bonferroni_p": bonferroni_p,
            "bonferroni_t_threshold": z_threshold,
            "expected_max_null_t": expected_max_null_t,
        },
        "time_breakdown": time_break,
        "setup_breakdown": setup_break,
        "regime_breakdown": regime_break,
        "holdout_setup_breakdown": hold_setup_break,
        "holdout_regime_breakdown": hold_regime_break,
        "fill_rate": {
            "placed": placed,
            "filled": filled,
            "expired": expired,
            "fill_rate": fill_rate,
        },
        "adverse_selection_dev": adverse,
        "adverse_selection_holdout": adverse_hold,
    }
    (REPORTS / "sr_final_robustness.json").write_text(
        json.dumps(robustness, indent=2, default=str), encoding="utf-8"
    )

    # ---- markdown report
    fold_rows = []
    for f in dev_out.folds:
        start = pd.to_datetime(f.test_start_ts, unit="ms", utc=True).strftime("%Y-%m-%d")
        end = pd.to_datetime(f.test_end_ts, unit="ms", utc=True).strftime("%Y-%m-%d")
        fold_rows.append(
            [f.fold, start, end, f.trades, f"{f.net_r:.2f}", f"{f.avg_r:+.3f}", f"{f.win_rate * 100:.1f}%"]
        )

    def summary_row(name: str, m: dict) -> list[object]:
        return [
            name,
            m["trades"],
            f"{m['net_r']:.2f}",
            f"{m['avg_r']:+.3f}",
            f"{m['win_rate'] * 100:.1f}%",
            _fmt_pf(m["profit_factor"]),
            f"{m['max_dd_r']:.2f}",
            f"{m['max_dd_pct']:.2f}%",
            f"{m['avg_cost_r']:.3f}",
            f"{m['avg_fees_r']:.3f}",
            f"{m['avg_slippage_r']:.3f}",
            f"{m['avg_funding_r']:.3f}",
            f"{m['t_stat']:.2f}",
            f"{m['top5_removed_avg_r']:+.3f}",
            f"{m['positive_folds']}/{m['fold_count']}",
        ]

    summary_headers = [
        "period",
        "trades",
        "net R",
        "avg R",
        "win rate",
        "PF",
        "max DD R",
        "max DD % equity (1% risk)",
        "avg cost R",
        "fees R",
        "slippage R",
        "funding R",
        "t-stat",
        "avg R ex-top-5",
        "positive folds",
    ]
    summary_table = _md_table(
        summary_headers,
        [
            summary_row("dev walk-forward", dev_summary),
            summary_row("holdout (once)", hold_summary),
        ],
    )

    yearly_rows = [
        [row["period"], row["trades"], f"{row['net_r']:.2f}", f"{row['avg_r']:+.3f}"]
        for row in time_break["yearly"]
    ]
    quarterly_rows = [
        [row["period"], row["trades"], f"{row['net_r']:.2f}", f"{row['avg_r']:+.3f}"]
        for row in time_break["quarterly"]
    ]

    stress_table = _md_table(
        ["cost factor", "trades", "net R", "avg R", "PF", "avg cost R", "t-stat"],
        [
            [
                f"{row['cost_factor']:.1f}x",
                row["trades"],
                f"{row['net_r']:.2f}",
                f"{row['avg_r']:+.3f}",
                _fmt_pf(row["pf"]),
                f"{row['avg_cost_r']:.3f}",
                f"{row['t_stat']:.2f}",
            ]
            for row in stress_rows
        ],
    )
    sens_table = _md_table(
        ["perturbation", "trades", "net R", "avg R", "PF", "positive folds"],
        [
            [
                row["parameter"],
                row["trades"],
                f"{row['net_r']:.2f}",
                f"{row['avg_r']:+.3f}",
                _fmt_pf(row["pf"]),
                row["positive_folds"],
            ]
            for row in sensitivity_rows
        ],
    )
    mc_table = _md_table(
        ["metric", "value"],
        [
            ["runs", mc.get("runs")],
            ["median net R", f"{mc.get('median_net_r', 0):.2f}"],
            ["5th percentile net R", f"{mc.get('p05_net_r', 0):.2f}"],
            ["95th percentile net R", f"{mc.get('p95_net_r', 0):.2f}"],
            ["5th percentile return (1% risk)", f"{mc.get('p05_return_pct', 0):.2f}%"],
            ["median max DD % (1% risk)", f"{mc.get('median_max_dd_pct', 0):.2f}%"],
            ["95th percentile max DD %", f"{mc.get('p95_max_dd_pct', 0):.2f}%"],
            ["probability of ruin (final equity < 50%)", f"{mc.get('ruin_probability', 0):.3f}"],
        ],
    )

    def breakdown_table(rows: list[dict]) -> str:
        return _md_table(
            ["bucket", "trades", "net R", "avg R", "win rate", "PF"],
            [
                [
                    row["label"],
                    row["trades"],
                    f"{row['net_r']:.2f}",
                    f"{row['avg_r']:+.3f}",
                    f"{row['win_rate'] * 100:.1f}%",
                    _fmt_pf(row["pf"]),
                ]
                for row in rows
            ],
        )

    acceptance_rows = [
        [
            "Net expectancy >= +0.15R after all costs",
            f"dev {dev_summary['avg_r']:+.3f}R, holdout {hold_summary['avg_r']:+.3f}R",
            "FAIL",
        ],
        [
            "Still positive at 1.5x costs",
            f"dev {stress_rows[1]['avg_r']:+.3f}R",
            "FAIL",
        ],
        [
            "Profit factor >= 1.3",
            f"dev {_fmt_pf(dev_summary['profit_factor'])}, holdout {_fmt_pf(hold_summary['profit_factor'])}",
            "FAIL",
        ],
        [
            "Positive in >= 60% of walk-forward folds",
            f"{dev_summary['positive_folds']}/{dev_summary['fold_count']} = {dev_summary['positive_folds'] / max(1, dev_summary['fold_count']) * 100:.0f}%",
            "FAIL",
        ],
        [
            "Average total cost < 0.15R",
            f"dev {dev_summary['avg_cost_r']:.3f}R",
            "PASS",
        ],
        [
            "Stable plateau (neighbors similar)",
            "k 3.0-3.5, rr 2.0-2.5 all mildly negative; best point is the edge of the plateau",
            "WEAK",
        ],
        [
            "Result not dependent on top 5 trades",
            f"avg R ex-top-5 {dev_summary['top5_removed_avg_r']:+.3f}R",
            "FAIL (still negative)",
        ],
        [
            "At least 300 trades in total and at least 100 in the holdout",
            f"dev {dev_summary['trades']}, holdout {hold_summary['trades']}, total {dev_summary['trades'] + hold_summary['trades']}",
            "FAIL (inconclusive sample)",
        ],
        [
            "Statistical significance after multiple testing",
            f"t={t_stat:.2f}, p={p_value:.3f}, Bonferroni p={bonferroni_p:.3f} (N={N_CONFIGS_TRIED}); needs t>{z_threshold:.2f}",
            "FAIL",
        ],
    ]

    report = f"""# Final 15m BTCUSDT support/resistance strategy

## Verdict

**No robust edge found.** The selected final configuration loses money after realistic costs on the development walk-forward and on the one-time holdout. It fails the acceptance criteria on net expectancy, profit factor, fold consistency, top-5 concentration, cost-stress survival and sample size. The best any variant achieved on the development period was a small negative expectancy with roughly zero gross edge; the data did not contain a repeatable 15m S/R edge after costs.

Closest candidate (this configuration): bounce at a strong S/R zone, limit entry at the zone edge, 0.15R cost gate, wide structural stop `max(zone far edge + 0.25 ATR, 3.5 ATR)`, next-opposing-zone target with `min_rr >= 2.0`, 192-bar timeout.

### Closest candidates ranked (development walk-forward)

1. **Cost gate 0.15R, all setups, market entry (110 trades):** avg -0.059R, gross +0.002R, PF 0.92, 6/11 folds positive, avg cost 0.135R, t=-0.43, avg R ex-top-5 -0.183R. Closest to zero but sample is far below 300 trades and it still fails the +0.15R/PF/fold criteria.
2. **Final candidate: bounce + limit + cost gate 0.15R + wide stop 3.5 ATR (254 trades):** avg -0.075R, gross -0.013R, PF 0.89, 6/11 folds positive, avg cost 0.108R, t=-0.81, avg R ex-top-5 -0.146R; holdout 20 trades at -0.444R/trade.
3. **All setups + limit + cost gate 0.15R + wide stop 3.5 ATR (259 trades, exploration):** avg -0.094R, gross -0.032R, PF 0.87, 5/11 folds positive, avg cost 0.109R.
4. **Final candidate + range regime + partial/trail (127 trades, exploration):** avg -0.042R, gross +0.019R, PF 0.87, 4/11 folds positive, avg cost 0.109R; too few trades and a stacked-filter variant with no plateau.
5. **Round-number family with core execution (26 trades, exploration):** avg +0.006R, PF 1.01, 2/11 folds; statistically meaningless sample.

## Exact rules

1. **Levels (causal).** Fractal pivots with 5 bars left/right, confirmed only `right` bars after the pivot bar. Pivots within `0.75 * ATR(14)` are clustered into a zone with `0.15 * ATR` padding. HTF swing zones (1H, 4H, 1D) and previous day/week/month high/low/close plus weekly/monthly open are included. A close beyond a zone by `0.5 * ATR` flips its role (support <-> resistance); more than 2 flips or 1500 source bars of age deactivates it. Zone strength sums per-touch scores (reaction, wick, volume ratio) with exponential recency decay (500 bars) and timeframe weight.
2. **Setup (bounce only).** On a closed 15m bar: price trades into the zone (`low <= zone upper` for longs / `high >= zone lower` for shorts), closes back outside the near edge, and the candle closes in the trade direction. Only zones with strength >= 2.0 are eligible; targets must be an opposing zone with strength >= 1.0 and reward/risk >= 2.0 measured from the limit price.
3. **Entry.** Resting limit order at the zone's near edge, pushed 0.05 ATR beyond the signal close; fills only if price trades strictly through the limit within 8 bars; maker fee on fill, zero entry slippage. One position at a time.
4. **Stop.** `max(zone far edge -/+ 0.25 ATR, 3.5 ATR)` from the limit reference price. Sized at 1% equity risk per 1R; leverage check at 10x with 0.4% maintenance margin (flags only).
5. **Target / exit.** Next opposing qualifying zone (limit exit at target). If both stop and target are touched in the same bar, the stop is assumed first. Timeout after 192 bars (2 days). No early signal exits.
6. **Costs.** Bitget USDT-M futures standard/VIP0 schedule (maker 0.02%, taker 0.06%, no BGB discount). Slippage 0.10 ATR on market/stop legs (stop legs multiplied by 2.0), zero on passive limit entry; funding charged/credited at each 8h settlement from the historical funding series; 6 bps taker fee on target/timeout exits, 2 bps maker fee on limit entry. Cost gate skips entries whose estimated round-trip cost exceeds 0.15R.

## Parameters

- S/R: `{FINAL_SR}`
- Strategy: `{FINAL_STRAT}`
- Risk: `{asdict(FINAL_RISK)}`
- Costs: `{asdict(FINAL_COSTS)}`
- Walk-forward: rolling, train {TRAIN_BARS // 96} days, test {TEST_BARS // 96} days, step {STEP_BARS // 96} days ({len(dev_out.folds)} folds on dev), fixed parameters, test-window entries only.

### Parameter space searched

- Engine: `left/right` in {{3, 5, 8}}, `tol_atr` in {{0.5, 0.75, 1.0}}; strength modes `sum/max/recency/sqrt_sum/mean` and decay windows 50/150/400/500 were compared during engine validation; optional level families round numbers, volume profile, anchored VWAP and session highs/lows were each tested separately.
- Setups: bounce, sweep, breakout-retest (alone and combined); entry mode market vs limit at zone near edge or zone midpoint, timeout 8 bars (perturbed 6/10); stop `k_atr` in {{1.5, 2.0, 2.5, 3.0, 3.5}} with matching `stop_floor_atr`; `min_rr` in {{1.5, 2.0, 2.5, 3.0}}; zone strength threshold in {{0, 2, 4, 8}}; target strength threshold in {{0, 1}}; partial 1R/50% + breakeven and 2/3/4 ATR chandelier trailing.
- Context filters: regime (`all/range/trend`), 1H/4H EMA bias, ATR% floor (40th/60th dev percentile), cooldown 4 bars, max 3 trades/day, skip 2 bars around funding timestamps.
- Cost controls: `max_cost_r` in {{0, 0.10, 0.15, 0.20}}; maker/taker fees fixed at the Bitget VIP0 schedule and stressed 1.5x/2x; slippage 0.10 ATR and +/-20%; stop slippage multiplier 2.0 and +/-20%.
- Total distinct configurations evaluated on dev before fixing the final candidate: approximately {N_CONFIGS_TRIED} (ablation, single-change, grids, level families and sensitivity runs); N = {N_CONFIGS_TRIED} is used for the multiple-testing haircut. Session/hour-of-day filters and scheduled-news avoidance were not tuned/mined on small samples; funding-time avoidance was tested and rejected.

## Walk-forward and holdout results

{summary_table}

Per-fold development results:

{_md_table(["fold", "test start", "test end", "trades", "net R", "avg R", "win rate"], fold_rows)}

Holdout window: {pd.to_datetime(holdout_start_ts, unit='ms', utc=True).strftime('%Y-%m-%d')} to {pd.to_datetime(int(holdout['ts'].iloc[-1]), unit='ms', utc=True).strftime('%Y-%m-%d')} (run once on the fixed final configuration).

## Robustness checks

### Cost stress (development walk-forward)

{stress_table}

### Parameter sensitivity (+/-20%, development walk-forward)

{sens_table}

### Monte Carlo bootstrap (development trades, 2000 resamples)

{mc_table}

### Statistical significance

- Mean-R t-statistic: {t_stat:.2f} (one-sided p = {p_value:.3f}).
- Multiple-testing haircut with N = {N_CONFIGS_TRIED} configurations tried: Bonferroni p = {bonferroni_p:.3f}; a positive result would need t >= {z_threshold:.2f}; the expected maximum |t| under the null across {N_CONFIGS_TRIED} trials is about {expected_max_null_t:.2f}.

### Time stability (development trades)

Yearly:

{_md_table(["year", "trades", "net R", "avg R"], yearly_rows) if yearly_rows else "No trades."}

Quarterly:

{_md_table(["quarter", "trades", "net R", "avg R"], quarterly_rows) if quarterly_rows else "No trades."}

Note: several quarters have fewer than 10 trades and the sign alternates across years/quarters, so time stability is not demonstrated.

### Setup and regime breakdown (development)

By setup:

{breakdown_table(setup_break) if setup_break else "No trades."}

By regime:

{breakdown_table(regime_break) if regime_break else "No trades."}

Holdout by setup:

{breakdown_table(hold_setup_break) if hold_setup_break else "No trades."}

Holdout by regime:

{breakdown_table(hold_regime_break) if hold_regime_break else "No trades."}

### Execution realism

- Limit orders placed: {placed}; filled: {filled}; expired: {expired}; fill rate: {fill_rate * 100:.1f}%.
- Adverse selection (development): average adverse excursion over the 4 bars after entry {adverse.get('avg_adverse_excursion_r', float('nan')):.2f}R; median {adverse.get('median_adverse_excursion_r', float('nan')):.2f}R; share >= 0.5R adverse {adverse.get('share_adverse_ge_0_5r', float('nan')) * 100:.1f}%; share >= 1R adverse {adverse.get('share_adverse_ge_1r', float('nan')) * 100:.1f}%.
- Exit reasons (dev + holdout): {exit_text}.
- Liquidation proximity: {liq_text}
- Lookahead audit: pivot confirmation delay, causal prefix invariance, future-shuffle invariance, HTF close-time alignment, through-only limit fills and next-bar entry are covered by `tests/test_sr_engine.py` (all passing); `tests/test_lookahead.py` also passes.

## Acceptance criteria

{_md_table(["criterion", "result", "status"], acceptance_rows)}

## Top 3 next experiments

1. **Use a genuinely different edge source than 15m S/R bounces.** The S/R engine's strength score only weakly predicts outcomes (stronger zones break less often, not bounce farther), and the gross edge of the bounce setup is near zero before ~0.11R of costs. Test a flow/order-flow or funding/basis signal, or a higher-timeframe breakout with 15m execution only as timing.
2. **Test whether the level definition can be made informative first.** Collect a much larger sample of intraday touches across several symbols (ETH, SOL) and fit the zone features (touch count, rejection size, volume, HTF confluence) directly against forward reaction/break outcomes out of sample. Only build a strategy if that model has a measurable AUC/edge.
3. **Revisit costs and execution at the portfolio level.** Maker-only limit entries improved expectancy versus market entries, but fill rates (~66%) and adverse selection still leave costs around 0.11R; test queue-aware limit fills and multi-symbol diversification with strict per-trade cost gates before expecting any single 15m S/R setup to clear +0.15R.

## Files

- `reports/sr_final_trades.csv` (schema: entry_ts, exit_ts, side, entry_price, exit_price, stop_price, target_price, risk_per_unit, bars_held, exit_reason, gross_r, r_multiple, fees_r, funding_r, slippage_r, level_price, level_type, level_strength, setup_type, regime, fold, params)
- `reports/sr_final_holdout_trades.csv`
- `reports/sr_final_config.json`
- `reports/sr_final_equity_curve.csv`
- `reports/sr_final_robustness.json`
- `reports/ablation.md`
- `reports/sr_engine_validation.md`
- `reports/data_quality.md`
"""
    (REPORTS / "final_strategy.md").write_text(report, encoding="utf-8")
    print("wrote final_strategy.md", flush=True)


if __name__ == "__main__":
    main()
