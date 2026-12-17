"""Walk-forward validation of Claudes_SupandRes improvements (dev split only).

Runs fixed-parameter rolling walk-forward on the dev window (everything before
the last 182 days) for each variant, writes a markdown table and JSON, and
saves the trades for the main variants. The holdout is intentionally untouched
here; it is evaluated once for the selected configuration in a separate step.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from bot.data import storage
from bot.strategies.claudes_supandres import ClaudesSupandRes
from bot.validation.sr_research import (
    split_dev_holdout,
    summarize_trades,
    walk_forward_fixed,
)

TRAIN_BARS = 365 * 96
TEST_BARS = 180 * 96
STEP_BARS = 180 * 96
WARMUP = 4000

VARIANTS: dict[str, dict] = {
    "baseline": {},
    "strength6": {"min_strength": 6.0},
    "rr_band": {"min_rr": 1.75, "max_rr": 3.0},
    "strength6_rr": {"min_strength": 6.0, "min_rr": 1.75, "max_rr": 3.0},
    "strength6_rr_cap17": {
        "min_strength": 6.0,
        "max_strength": 17.0,
        "min_rr": 1.75,
        "max_rr": 3.0,
    },
    "fixed_target": {"retarget_targets": 0},
    "trail_off": {"trail": 0},
    "trail_breakeven": {"trail_breakeven": 1},
    "trail_breakeven_wider": {"trail_breakeven": 1, "trail_buf_atr": 1.0},
    "strength6_rr_fixed": {
        "min_strength": 6.0,
        "min_rr": 1.75,
        "max_rr": 3.0,
        "retarget_targets": 0,
    },
    "strength6_rr_be": {
        "min_strength": 6.0,
        "min_rr": 1.75,
        "max_rr": 3.0,
        "trail_breakeven": 1,
    },
    "strength6_rr_fixed_be": {
        "min_strength": 6.0,
        "min_rr": 1.75,
        "max_rr": 3.0,
        "retarget_targets": 0,
        "trail_breakeven": 1,
    },
    "strength6_rr_fixed_be_wider": {
        "min_strength": 6.0,
        "min_rr": 1.75,
        "max_rr": 3.0,
        "retarget_targets": 0,
        "trail_breakeven": 1,
        "trail_buf_atr": 1.0,
    },
}


def run_variant(dev: pd.DataFrame, overrides: dict, name: str) -> tuple[dict, pd.DataFrame]:
    strategy = ClaudesSupandRes(**overrides)
    risk = strategy.risk_for_params(strategy.params)
    costs = strategy.costs_from_params(strategy.params, funding_enabled=True)
    t0 = time.time()
    out = walk_forward_fixed(
        dev,
        strategy,
        risk,
        costs=costs,
        train_bars=TRAIN_BARS,
        test_bars=TEST_BARS,
        step_bars=STEP_BARS,
        warmup=WARMUP,
    )
    summary = summarize_trades(out.trades, folds=out.folds)
    exits: dict[str, dict[str, float]] = {}
    if not out.trades.empty:
        grouped = out.trades.groupby("exit_reason")["r_multiple"].agg(["size", "sum", "mean"])
        for reason, row in grouped.iterrows():
            exits[str(reason)] = {
                "size": int(row["size"]),
                "sum": float(row["sum"]),
                "mean": float(row["mean"]),
            }
    summary["exits"] = exits
    summary["counters"] = out.counters
    summary["seconds"] = round(time.time() - t0, 1)
    summary["overrides"] = overrides
    return summary, out.trades


def write_markdown(results: dict[str, dict]) -> None:
    lines = [
        "# Claudes_SupandRes improvement — dev walk-forward",
        "",
        f"Fixed-parameter rolling walk-forward on dev only; train {TRAIN_BARS // 96}d, "
        f"test {TEST_BARS // 96}d, step {STEP_BARS // 96}d, warmup {WARMUP} bars. "
        "Costs: maker 2 bps / taker 6 bps, 0.05 ATR slippage, 1 bp/8h funding proxy. "
        "Holdout untouched.",
        "",
        "| variant | trades | net R | avg R | win % | PF | max DD R | folds + | avg cost R | t-stat | top5-removed avg R |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in results.items():
        lines.append(
            f"| {name} | {s['trades']} | {s['net_r']:.2f} | {s['avg_r']:.3f} | "
            f"{100*s['win_rate']:.1f} | {s['profit_factor']:.2f} | {s['max_dd_r']:.2f} | "
            f"{s['positive_folds']}/{s['fold_count']} | {s['avg_cost_r']:.3f} | "
            f"{s['t_stat']:.2f} | {s['top5_removed_avg_r']:.3f} |"
        )
    fold_count = max((len(s.get("folds", [])) for s in results.values()), default=11)
    lines += [
        "",
        "## Per-fold net R (trades)",
        "",
        "| variant | " + " | ".join(f"f{i}" for i in range(fold_count)) + " |",
        "|---|" + "---:|" * fold_count,
    ]
    for name, s in results.items():
        cells = [f"{f['net_r']:.1f} ({f['trades']})" for f in s.get("folds", [])]
        while len(cells) < fold_count:
            cells.append("")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Exit breakdown", ""]
    for name, s in results.items():
        parts = []
        for reason, agg in s.get("exits", {}).items():
            parts.append(
                f"{reason}: {int(agg['size'])} trades, {agg['sum']:.1f}R, avg {agg['mean']:.2f}"
            )
        lines.append(f"- **{name}**: " + "; ".join(parts))
    Path("reports/claudes_improvement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    import sys

    if "--render" in sys.argv:
        results = json.loads(Path("reports/claudes_improvement_dev.json").read_text(encoding="utf-8"))
        write_markdown(results)
        print("rendered reports/claudes_improvement.md", flush=True)
        return
    frame = storage.read_frame(Path("data/ohlcv/USDT-FUTURES/BTCUSDT/15m.parquet")).reset_index(drop=True)
    dev, holdout = split_dev_holdout(frame)
    print(
        f"bars full={len(frame)} dev={len(dev)} holdout={len(holdout)} "
        f"dev_end={pd.to_datetime(int(dev.ts.max()), unit='ms')} "
        f"holdout_start={pd.to_datetime(int(holdout.ts.min()), unit='ms')}",
        flush=True,
    )
    results: dict[str, dict] = {}
    trades_by_name: dict[str, pd.DataFrame] = {}
    for name, overrides in VARIANTS.items():
        summary, trades = run_variant(dev, overrides, name)
        results[name] = summary
        trades_by_name[name] = trades
        print(
            f"{name:30s} trades={summary['trades']:3d} netR={summary['net_r']:8.2f} "
            f"avgR={summary['avg_r']:7.3f} win={100*summary['win_rate']:5.1f}% "
            f"PF={summary['profit_factor']:5.2f} folds+={summary['positive_folds']}/{summary['fold_count']} "
            f"t={summary['t_stat']:5.2f} cost={summary['avg_cost_r']:.3f} ({summary['seconds']}s)",
            flush=True,
        )

    out_json = Path("reports/claudes_improvement_dev.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name in ("baseline", "strength6_rr", "strength6_rr_fixed_be"):
        if not trades_by_name[name].empty:
            trades_by_name[name].to_csv(f"reports/claudes_wf_{name}.csv", index=False)

    write_markdown(results)
    print("wrote reports/claudes_improvement.md and .json", flush=True)


if __name__ == "__main__":
    main()
