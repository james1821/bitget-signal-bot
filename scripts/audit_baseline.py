"""Write reports/baseline.json — the exact pre-change reference point."""

import json
from pathlib import Path

import pandas as pd

reports = Path("reports")
trades = pd.read_csv(reports / "SPOT_BTCUSDT_15m_15min_trade_trades.csv")
summary = pd.read_csv(reports / "SPOT_BTCUSDT_15m_15min_trade_summary.csv")
folds = pd.read_csv(reports / "SPOT_BTCUSDT_15m_15min_trade_folds.csv")

r = trades["r_multiple"]
wins = r[r > 0]
losses = r[r < 0]
pre_slip_gross = trades["gross_r"] + trades["slippage_r"]

def drawdown_pct(returns: pd.Series, risk_per_trade: float = 0.01) -> float:
    curve = (1.0 + returns * risk_per_trade).cumprod()
    peak = curve.cummax()
    return float((1.0 - curve / peak).max() * 100.0)


payload = {
    "description": (
        "Baseline of 15_min_trade SPOT/BTCUSDT 15m BEFORE any change in this task. "
        "Produced by the command recorded under 'reproduce_command'. The walk-forward "
        "re-selects parameters per fold, which is the behaviour later steps replace."
    ),
    "reproduce_command": (
        "python -m bot.cli validate --symbol BTCUSDT --market SPOT --timeframe 15m "
        "--strategy 15_min_trade --train-bars 17280 --test-bars 5760 --step-bars 5760 "
        "--no-robustness --reports-dir reports/baseline"
    ),
    "config": {
        "market": "SPOT",
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "strategy": "15_min_trade",
        "train_bars": 17280,
        "test_bars": 5760,
        "step_bars": 5760,
        "folds": int(len(folds)),
        "trials": 81,
        "per_fold_reoptimisation": True,
        "costs": {
            "taker_fee_bps": 6.0,
            "maker_fee_bps": 2.0,
            "use_maker_fee": False,
            "slippage_bps": 5.0,
            "funding_enabled": True,
        },
    },
    "headline": {
        "trades": int(len(r)),
        "win_rate": round(float(len(wins) / len(r)), 4),
        "expectancy_r": round(float(r.mean()), 4),
        "net_r": round(float(r.sum()), 2),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 4),
        "avg_win_r": round(float(wins.mean()), 4),
        "avg_loss_r": round(float(losses.mean()), 4),
        "max_dd_pct": round(drawdown_pct(r), 2),
        "fold_count": int(len(folds)),
        "positive_folds": int((folds["test_expectancy_r"] > 0).sum()),
    },
    "costs": {
        "gross_r_as_recorded": round(float(trades["gross_r"].sum()), 2),
        "note_gross_r_embeds_slippage": True,
        "gross_r_before_any_cost": round(float(pre_slip_gross.sum()), 2),
        "fees_r": round(float(trades["fees_r"].sum()), 2),
        "slippage_r": round(float(trades["slippage_r"].sum()), 2),
        "funding_r": round(float(trades["funding_r"].sum()), 2),
        "avg_cost_r_per_trade": round(
            float((trades["fees_r"] + trades["slippage_r"]).mean()), 4
        ),
    },
    "summary_csv": {
        row["metric"]: row["value"] for _, row in summary.iterrows()
    },
}

out = reports / "baseline.json"
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload["headline"], indent=2))
print(json.dumps(payload["costs"], indent=2))
print("wrote", out)
