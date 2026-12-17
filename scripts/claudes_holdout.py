"""One-time holdout evaluation for the selected Claudes_SupandRes config."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bot.data import storage
from bot.strategies.claudes_supandres import ClaudesSupandRes
from bot.validation.sr_research import (
    run_window,
    split_dev_holdout,
    summarize_trades,
    time_breakdown,
)

FINAL_OVERRIDES: dict = {
    "min_strength": 6.0,
    "min_rr": 1.75,
    "max_rr": 3.0,
    "trail_breakeven": 1,
}
WARMUP_BARS = 4000


def main() -> None:
    frame = storage.read_frame(Path("data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet")).reset_index(drop=True)
    _, holdout = split_dev_holdout(frame)
    holdout_start = int(holdout["ts"].min())
    first_idx = int(frame.index[frame["ts"] >= holdout_start][0])
    slice_start = max(0, first_idx - WARMUP_BARS)
    sl = frame.iloc[slice_start:].reset_index(drop=True)
    strategy = ClaudesSupandRes(**FINAL_OVERRIDES)
    risk = strategy.risk_for_params(strategy.params)
    costs = strategy.costs_from_params(strategy.params, funding_enabled=True)
    trades, counters = run_window(
        sl,
        strategy,
        risk,
        costs=costs,
        interval_ms=900_000,
        perp=True,
        start_ts=holdout_start,
    )
    summary = summarize_trades(trades)
    summary["counters"] = counters
    summary["overrides"] = FINAL_OVERRIDES
    summary["holdout_start_ts"] = holdout_start
    summary["holdout_bars"] = int(len(holdout))
    summary["time_breakdown"] = time_breakdown(trades)
    exits: dict[str, dict[str, float]] = {}
    if not trades.empty:
        grouped = trades.groupby("exit_reason")["r_multiple"].agg(["size", "sum", "mean"])
        for reason, row in grouped.iterrows():
            exits[str(reason)] = {
                "size": int(row["size"]),
                "sum": float(row["sum"]),
                "mean": float(row["mean"]),
            }
    summary["exits"] = exits
    Path("reports/claudes_holdout.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not trades.empty:
        trades.to_csv("reports/claudes_holdout_trades.csv", index=False)
    print(
        f"holdout {pd.to_datetime(holdout_start, unit='ms').date()}.."
        f"{pd.to_datetime(int(frame.ts.max()), unit='ms').date()} "
        f"trades={summary['trades']} netR={summary['net_r']:.2f} avgR={summary['avg_r']:.3f} "
        f"win={100*summary['win_rate']:.1f}% PF={summary['profit_factor']:.2f} "
        f"maxDD={summary['max_dd_r']:.2f}R t={summary['t_stat']:.2f} "
        f"cost={summary['avg_cost_r']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
