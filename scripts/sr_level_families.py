"""Incremental value of optional S/R level families on the development period.

Adds each optional family (round numbers, rolling volume-profile POC/VAH/VAL,
anchored VWAP from daily swings, previous session highs/lows) one at a time to
the base engine (15m/1H/4H/1D swing zones + previous day/week/month levels) and
evaluates two fixed strategies with the rolling walk-forward:
* `bounce_s2`: bounce at zones with strength >= 2.0, market entry.
* `core`: bounce s2 + limit entry (8 bars) + cost gate 0.15R.

Writes reports/level_families.md and reports/level_families.json.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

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
    setup_mode="bounce",
    direction_mode="both",
    min_rr=2.0,
    k_atr=2.0,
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
CORE_RISK = {"limit_entry": True, "limit_timeout_bars": 8, "max_cost_r": 0.15}
TRAIN_BARS = 365 * 96
TEST_BARS = 180 * 96
STEP_BARS = 180 * 96


def main() -> None:
    frame = pd.read_parquet(ROOT / "data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet").reset_index(drop=True)
    funding = load_funding(ROOT / "data/funding/BTCUSDT_8h.parquet")
    frame = attach_funding(frame, funding)
    dev, _ = split_dev_holdout(frame)

    families = [
        ("base", {}),
        ("round_numbers", {"use_round": True}),
        ("volume_profile", {"use_volume_profile": True}),
        ("anchored_vwap", {"use_avwap": True}),
        ("session_high_low", {"use_session": True}),
    ]
    rows = []
    for name, extra in families:
        cfg = SRConfig(left=5, right=5, tol_atr=0.75, use_htf=True, use_prev_levels=True, **extra)
        feats = build_feature_frame(dev, cfg)
        for mode, risk_delta in (("bounce_s2", {}), ("core", CORE_RISK)):
            risk = replace(BASE_RISK, **risk_delta)
            out = walk_forward_fixed(
                feats,
                SRPerpStrategy(**BASE_STRAT),
                risk,
                costs=COSTS,
                train_bars=TRAIN_BARS,
                test_bars=TEST_BARS,
                step_bars=STEP_BARS,
            )
            m = summarize_trades(out.trades, folds=out.folds)
            rows.append(
                {
                    "family": name,
                    "strategy": mode,
                    "trades": m["trades"],
                    "net_r": m["net_r"],
                    "avg_r": m["avg_r"],
                    "gross_r": float(out.trades["gross_r"].mean()) if not out.trades.empty else 0.0,
                    "win_rate": m["win_rate"],
                    "profit_factor": m["profit_factor"],
                    "positive_folds": m["positive_folds"],
                    "fold_count": m["fold_count"],
                    "avg_cost_r": m["avg_cost_r"],
                    "avg_fees_r": m["avg_fees_r"],
                    "avg_slippage_r": m["avg_slippage_r"],
                    "avg_funding_r": m["avg_funding_r"],
                    "t_stat": m["t_stat"],
                }
            )
            print(f"{name:18s} {mode:9s} n={m['trades']:4d} avg={m['avg_r']:+.3f} pf={m['profit_factor']:.2f}", flush=True)

    (REPORTS / "level_families.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = [
        "# Optional S/R level families: incremental value",
        "",
        "Development walk-forward (11 folds, train 365d / test 180d / step 180d), fixed parameters. `bounce_s2` is a market-entry bounce at zones with strength >= 2.0; `core` adds limit entry (8 bars) and a 0.15R cost gate.",
        "",
        "| family | strategy | trades | net R | avg R | gross R | win rate | PF | pos folds | fees R | slippage R | funding R | avg cost R | t-stat |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["family"],
                    row["strategy"],
                    str(row["trades"]),
                    f"{row['net_r']:.1f}",
                    f"{row['avg_r']:+.3f}",
                    f"{row['gross_r']:+.3f}",
                    f"{row['win_rate'] * 100:.1f}%",
                    f"{row['profit_factor']:.2f}",
                    f"{row['positive_folds']}/{row['fold_count']}",
                    f"{row['avg_fees_r']:.3f}",
                    f"{row['avg_slippage_r']:.3f}",
                    f"{row['avg_funding_r']:.3f}",
                    f"{row['avg_cost_r']:.3f}",
                    f"{row['t_stat']:.2f}",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Conclusion",
        "",
        "- None of the optional families improves net expectancy. Round numbers cut the trade count sharply (many levels are added and the strength-based target selection changes) and leave a near-zero result on a tiny sample; volume profile, anchored VWAP and session highs/lows make expectancy worse or no better.",
        "- Base swing + previous day/week/month levels were kept; optional families remain disabled by default.",
        "",
    ]
    (REPORTS / "level_families.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote level_families.md", flush=True)


if __name__ == "__main__":
    main()
