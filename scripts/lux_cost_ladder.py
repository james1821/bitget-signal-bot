"""Cost ladder for the LuxAlgo families on a stored 15m series.

Reports the best configuration per strategy at three cost levels: zero (what the
rules would earn with no friction), maker (2bp fee + 2bp slippage) and the
project's default taker model (6bp fee + 5bp slippage). The gap between the
first and third column is the cost drag, which is the whole story on 15m.

Usage:
    python scripts/lux_cost_ladder.py [--symbol BTCUSDT] [--market SPOT] [--timeframe 15m]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bot.backtest.costs import Costs
from bot.backtest.data import load_frame
from bot.backtest.runner import results_table, run_many
from bot.strategies import all_candidates
from bot.strategies.luxalgo import LUX_STRATEGIES

MODELS = {
    "zero": Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False),
    "maker": Costs(
        taker_fee_bps=2.0,
        maker_fee_bps=2.0,
        use_maker_fee=False,
        slippage_bps=2.0,
        funding_enabled=False,
    ),
    "taker": Costs(
        taker_fee_bps=6.0,
        maker_fee_bps=2.0,
        use_maker_fee=False,
        slippage_bps=5.0,
        funding_enabled=True,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market", default="SPOT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--min-trades", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("reports/luxalgo_15m_costs.csv"))
    args = parser.parse_args()

    frame = load_frame(Path("data/ohlcv"), args.market, args.symbol, args.timeframe)
    candidates = all_candidates([cls.name for cls in LUX_STRATEGIES])

    rows = []
    for label, costs in MODELS.items():
        table = results_table(
            run_many(frame, candidates, interval=args.timeframe, costs=costs, perp=False)
        )
        table = table[table["trades"] >= args.min_trades]
        best = table.sort_values("expectancy_r", ascending=False).groupby("strategy").head(1)
        for _, row in best.iterrows():
            param_cols = [c for c in table.columns if c.startswith("p_")]
            params = {c: row[c] for c in param_cols if pd.notna(row[c])}
            rows.append(
                {
                    "strategy": row["strategy"],
                    "cost_model": label,
                    "params": ";".join(f"{k[2:]}={v:g}" for k, v in sorted(params.items())),
                    "trades": int(row["trades"]),
                    "win_rate": round(float(row["win_rate"]), 4),
                    "expectancy_r": round(float(row["expectancy_r"]), 4),
                    "profit_factor": round(float(row["profit_factor"]), 4),
                    "max_dd_pct": round(float(row["max_dd_pct"]), 2),
                }
            )

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"\nWrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()
