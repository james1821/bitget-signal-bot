# Plain-language summary: 15m BTCUSDT support/resistance strategy

## Verdict

**No robust edge found.** I built and validated a causal 15m support/resistance engine on seven years of BTCUSDT perpetual data (2020-01-01 to 2026-12-16, 243,975 bars, no gaps or duplicates), tested bounce, sweep and breakout-retest setups with realistic costs, and ran fixed-parameter walk-forward tests over 11 folds. Nothing came close to the acceptance criteria. The final candidate lost money on the development walk-forward (-0.075R/trade, PF 0.89) and on the untouched six-month holdout (-0.444R/trade over only 20 trades).

The honest answer is that the 15m S/R setups tested here do not contain a repeatable edge after realistic fees, slippage and funding. Gross expectancy is roughly zero at best, and costs of about 0.11R per trade turn that into a loss.

## What worked

- **Data and validation:** 15m/1H/4H/1D history from Bitget back to 2020, zero gaps/duplicates, plus an 8h funding series from 2020 (Binance proxy cross-checked against Bitget's recent 100 settlements: correlation 0.51, mean absolute difference 0.34 bps). Details in `reports/data_quality.md`.
- **Causal S/R engine:** pivots only become known `right` bars after they form, HTF bars only after they close, zones flip/invalidate with a buffer, and prefix + future-shuffle tests prove no lookahead.
- **Realistic execution:** limit entries fill only when price trades strictly through the level; maker/taker fees are separate (Bitget VIP0: 0.02%/0.06%); slippage scales with ATR and doubles on stop exits; funding is charged per 8h settlement; intrabar stop-first; liquidation flags are recorded.
- **Cost control:** limit entries + a 0.15R cost gate + wider structural stops (3.5 ATR) cut average total cost from ~0.30R to ~0.11R per trade and brought gross expectancy to about zero (limit fill rate 66%).
- **Level strength is weakly informative:** stronger zones break less often out of sample (resolved reaction rate 71% for weak vs 81% for strong), but they do not produce larger bounces (average favourable excursion ~1.0-1.15 ATR in every bucket; Spearman correlation with reaction 0.018, with favourable excursion -0.050).

## What did not work

- **Raw edge:** baseline market-entry S/R (all setups) lost -0.296R/trade on 2,144 trades, 0/11 positive folds, and was negative before costs (-0.114R gross). All three setups lost gross; all regimes and every year lost.
- **Filters and exits:** strength filters, regime filters (ADX/1H bias), HTF 1H/4H bias, volatility floors, partial exits/breakeven/trailing, cooldown, daily trade cap, funding avoidance, optional level families (round numbers, volume profile, anchored VWAP, session highs/lows) did not create a positive edge. None improved net expectancy reliably.
- **Final candidate:** bounce at strong zones, limit entry, 0.15R cost gate, `max(zone far edge + 0.25 ATR, 3.5 ATR)` stop, next-opposing-zone target with min RR 2.0. Development: 254 trades, -19.0R, -0.075R/trade, PF 0.89, 6/11 folds positive, avg cost 0.108R, t=-0.81, top-5-removed -0.146R. Holdout (run once): 20 trades, -8.9R, -0.444R/trade, PF 0.48.
- **Acceptance criteria:** all failed. Net expectancy is negative (needs >= +0.15R), 1.5x cost stress is still negative (-0.128R), PF 0.89 (needs 1.3), 55% positive folds (needs 60%), only 274 trades total and 20 in holdout (needs 300 total / 100 holdout, so the result is inconclusive as well as negative), and the t-statistic is -0.81 (Bonferroni-adjusted p = 1.0 across ~100 configurations tried). Only the average cost (<0.15R) passed.

## Ranked closest candidates (development walk-forward)

1. **Cost gate 0.15R, all setups, market entry:** 110 trades, -0.059R/trade, gross +0.002R, PF 0.92, 6/11 folds positive, cost 0.135R, t=-0.43. Closest to zero but too few trades and still negative.
2. **Final candidate (bounce + limit + gate 0.15R + wide stop 3.5 ATR):** 254 trades, -0.075R/trade, gross -0.013R, PF 0.89, 6/11 folds, cost 0.108R; holdout 20 trades at -0.444R.
3. **All setups + limit + gate 0.15R + wide stop 3.5 ATR (exploration):** 259 trades, -0.094R/trade, gross -0.032R, PF 0.87, 5/11 folds, cost 0.109R.
4. **Final candidate + range regime + partial/trail (exploration):** 127 trades, -0.042R/trade, gross +0.019R, PF 0.87, 4/11 folds, cost 0.109R; too few trades and no plateau.
5. **Round-number family with core execution (exploration):** 26 trades, +0.006R/trade, PF 1.01, 2/11 folds; statistically meaningless sample.

## Top 3 next experiments

1. **Change the edge source, not the parameters.** Test order-flow/liquidation or funding/basis signals, or a higher-timeframe breakout with 15m used only for timing. The 15m S/R bounce edge is roughly zero gross.
2. **Make the level model informative first.** Collect a much larger multi-symbol touch sample (ETH, SOL, etc.) and fit zone features directly to forward reaction/break outcomes out of sample (e.g., AUC/log-loss). Only build a strategy if the level model shows measurable predictive power.
3. **Attack execution/cost at portfolio level.** Explore queue-aware maker fills, fill-rate/ adverse-selection modelling and multi-symbol diversification with strict per-trade cost gates; even at 0.11R average cost, a zero-gross strategy cannot clear +0.15R net.

## Deliverables

- Code: `src/bot/features/sr_levels.py`, `src/bot/strategies/sr_perp.py`, `src/bot/validation/sr_research.py`, `src/bot/backtest/engine.py`, `src/bot/strategies/base.py`, `scripts/sync_sr_data.py`, `scripts/sr_engine_validation.py`, `scripts/sr_ablation.py`, `scripts/sr_engine_grid.py`, `scripts/sr_level_families.py`, `scripts/sr_final_eval.py`, `tests/test_sr_engine.py`.
- Reports: `reports/data_quality.md`, `reports/sr_engine_validation.md`, `reports/ablation.md`, `reports/level_families.md`, `reports/final_strategy.md`, `reports/summary.md`.
- Final configuration artifacts: `reports/sr_final_trades.csv` (required schema, 254 dev + 20 holdout trades), `reports/sr_final_holdout_trades.csv`, `reports/sr_final_config.json`, `reports/sr_final_equity_curve.csv`, `reports/sr_final_robustness.json`, `reports/sr_grid_k_rr.csv`, `reports/sr_grid_lr_tol.csv`.
