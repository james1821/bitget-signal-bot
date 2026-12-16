"""Left/right pivot confirmation x clustering tolerance grid for the S/R strategy.

Rebuilds causal S/R features for each (left/right, tol_atr) combination on the
development period and runs the fixed-parameter rolling walk-forward with the
bounce s2 + limit entry + cost gate 0.15R strategy (k_ATR 2.0). Writes
reports/sr_grid_lr_tol.csv (net R and trade count heatmap source).
"""

from __future__ import annotations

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
RISK = RiskParams(
    atr_n=14,
    stop_atr=2.0,
    take_profit_atr=0.0,
    max_holding_bars=192,
    signal_exit_enabled=False,
    limit_entry=True,
    limit_timeout_bars=8,
    limit_require_through=True,
    limit_cancel_on_signal_gone=False,
    stop_floor_atr=2.0,
    stop_slippage_mult=2.0,
    leverage=10.0,
    risk_per_trade=0.01,
    max_cost_r=0.15,
)
STRAT = dict(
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
TRAIN_BARS = 365 * 96
TEST_BARS = 180 * 96
STEP_BARS = 180 * 96


def main() -> None:
    frame = pd.read_parquet(ROOT / "data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet").reset_index(drop=True)
    funding = load_funding(ROOT / "data/funding/BTCUSDT_8h.parquet")
    frame = attach_funding(frame, funding)
    dev, _ = split_dev_holdout(frame)
    rows = []
    for lr in (3, 5, 8):
        for tol in (0.5, 0.75, 1.0):
            cfg = SRConfig(left=lr, right=lr, tol_atr=tol, use_htf=True, use_prev_levels=True)
            feats = build_feature_frame(dev, cfg)
            out = walk_forward_fixed(
                feats,
                SRPerpStrategy(**STRAT),
                RISK,
                costs=COSTS,
                train_bars=TRAIN_BARS,
                test_bars=TEST_BARS,
                step_bars=STEP_BARS,
            )
            m = summarize_trades(out.trades, folds=out.folds)
            print(
                f"lr={lr} tol={tol} n={m['trades']} net={m['net_r']:.1f} avg={m['avg_r']:+.3f} pf={m['profit_factor']:.2f} posf={m['positive_folds']}/{m['fold_count']}",
                flush=True,
            )
            rows.append(
                {
                    "left_right": lr,
                    "tol_atr": tol,
                    "trades": m["trades"],
                    "net_r": m["net_r"],
                    "avg_r": m["avg_r"],
                    "pf": m["profit_factor"],
                    "pos_folds": m["positive_folds"],
                }
            )
    pd.DataFrame(rows).to_csv(REPORTS / "sr_grid_lr_tol.csv", index=False)
    print("wrote sr_grid_lr_tol.csv", flush=True)


if __name__ == "__main__":
    main()
