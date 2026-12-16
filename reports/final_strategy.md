# Final 15m BTCUSDT support/resistance strategy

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

- S/R: `SRConfig(left=5, right=5, tol_atr=0.75, zone_pad_atr=0.15, decay_bars=500, max_age_bars=1500, flip_buffer_atr=0.5, max_flips=2, n_levels=3, use_htf=True, use_prev_levels=True, use_round=False, round_steps=(1000.0, 500.0), round_weight=1.5, use_volume_profile=False, vp_lookback_days=30, vp_bins=50, use_avwap=False, avwap_weight=1.5, use_session=False, session_hours=8, tf_weights=(('15m', 1.0), ('1H', 1.5), ('4H', 2.0), ('1D', 3.0)), strength_mode='sum', prev_day_weight=1.5, prev_week_weight=2.0, prev_month_weight=2.5, open_weight=1.8, vp_poc_weight=2.0, vp_va_weight=1.5, session_weight=1.2)`
- Strategy: `{'setup_mode': 'bounce', 'direction_mode': 'both', 'min_rr': 2.0, 'k_atr': 3.5, 'buffer_atr': 0.25, 'min_zone_strength': 2.0, 'min_target_strength': 1.0, 'entry_edge': 'near', 'min_wick_atr': 0.0, 'breakout_buffer_atr': 0.5, 'expansion_mult': 1.2, 'retest_window_bars': 16, 'retest_tol_atr': 0.1, 'limit_offset_atr': 0.05, 'min_vol_pct': 0.0, 'min_adx': 0.0, 'max_adx': 0.0, 'regime_mode': 'all', 'htf_bias_filter': 'none', 'avoid_funding_bars': 0, 'n_levels': 3, 'sweep_wick_atr': 0.0}`
- Risk: `{'atr_n': 14, 'stop_atr': 2.0, 'take_profit_atr': 0.0, 'max_holding_bars': 192, 'intrabar_priority': 'stop_first', 'trail_atr': 0.0, 'breakeven_atr': 0.0, 'cooldown_bars': 0, 'min_risk_cost_multiple': 0.0, 'max_daily_loss_r': 0.0, 'long_only': False, 'max_cost_r': 0.15, 'min_stop_pct': 0.0, 'min_stop_atr': 0.0, 'stop_floor_atr': 3.5, 'min_hold_bars': 0, 'signal_exit_enabled': False, 'limit_entry': True, 'limit_timeout_bars': 8, 'htf_ema_bars': 0, 'htf_slope_bars': 16, 'min_vol_pct': 0.0, 'min_adx': 0.0, 'adx_n': 14, 'partial_exit_r': 0.0, 'partial_exit_fraction': 0.5, 'max_trades_per_day': 0, 'min_setup_score': 0.0, 'session_hours': (), 'htf_use_columns': False, 'min_htf_adx': 0.0, 'htf_prefix': 'htf', 'limit_require_through': True, 'limit_cancel_on_signal_gone': False, 'stop_slippage_mult': 2.0, 'leverage': 10.0, 'risk_per_trade': 0.01, 'maint_margin_pct': 0.004}`
- Costs: `{'taker_fee_bps': 6.0, 'maker_fee_bps': 2.0, 'use_maker_fee': False, 'slippage_bps': 0.0, 'funding_enabled': True, 'slippage_model': 'atr', 'slippage_atr_frac': 0.1, 'slippage_range_frac': 0.0, 'funding_rate_8h_bps': 0.0}`
- Walk-forward: rolling, train 365 days, test 180 days, step 180 days (11 folds on dev), fixed parameters, test-window entries only.

### Parameter space searched

- Engine: `left/right` in {3, 5, 8}, `tol_atr` in {0.5, 0.75, 1.0}; strength modes `sum/max/recency/sqrt_sum/mean` and decay windows 50/150/400/500 were compared during engine validation; optional level families round numbers, volume profile, anchored VWAP and session highs/lows were each tested separately.
- Setups: bounce, sweep, breakout-retest (alone and combined); entry mode market vs limit at zone near edge or zone midpoint, timeout 8 bars (perturbed 6/10); stop `k_atr` in {1.5, 2.0, 2.5, 3.0, 3.5} with matching `stop_floor_atr`; `min_rr` in {1.5, 2.0, 2.5, 3.0}; zone strength threshold in {0, 2, 4, 8}; target strength threshold in {0, 1}; partial 1R/50% + breakeven and 2/3/4 ATR chandelier trailing.
- Context filters: regime (`all/range/trend`), 1H/4H EMA bias, ATR% floor (40th/60th dev percentile), cooldown 4 bars, max 3 trades/day, skip 2 bars around funding timestamps.
- Cost controls: `max_cost_r` in {0, 0.10, 0.15, 0.20}; maker/taker fees fixed at the Bitget VIP0 schedule and stressed 1.5x/2x; slippage 0.10 ATR and +/-20%; stop slippage multiplier 2.0 and +/-20%.
- Total distinct configurations evaluated on dev before fixing the final candidate: approximately 100 (ablation, single-change, grids, level families and sensitivity runs). A conservative N = 100 is used for the multiple-testing haircut. Session/hour-of-day filters and scheduled-news avoidance were not tuned/mined on the small samples; funding-time avoidance was tested and rejected.

## Walk-forward and holdout results

| period | trades | net R | avg R | win rate | PF | max DD R | max DD % equity (1% risk) | avg cost R | fees R | slippage R | funding R | t-stat | avg R ex-top-5 | positive folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev walk-forward | 254 | -19.03 | -0.075 | 35.4% | 0.89 | 39.33 | 33.50% | 0.108 | 0.062 | 0.046 | -0.000 | -0.81 | -0.146 | 6/11 |
| holdout (once) | 20 | -8.88 | -0.444 | 20.0% | 0.48 | 8.88 | 8.68% | 0.130 | 0.080 | 0.050 | 0.000 | -1.44 | -1.142 | 0/1 |

Per-fold development results:

| fold | test start | test end | trades | net R | avg R | win rate |
|---|---|---|---|---|---|---|
| 0 | 2020-12-31 | 2021-06-28 | 24 | 4.34 | +0.181 | 41.7% |
| 1 | 2021-06-29 | 2021-12-25 | 26 | 3.70 | +0.142 | 38.5% |
| 2 | 2021-12-26 | 2022-06-23 | 19 | -3.86 | -0.203 | 31.6% |
| 3 | 2022-06-24 | 2022-12-20 | 31 | -10.45 | -0.337 | 29.0% |
| 4 | 2022-12-21 | 2023-06-18 | 17 | 2.68 | +0.158 | 41.2% |
| 5 | 2023-06-19 | 2023-12-15 | 17 | -6.97 | -0.410 | 23.5% |
| 6 | 2023-12-16 | 2024-06-12 | 16 | 1.68 | +0.105 | 50.0% |
| 7 | 2024-06-13 | 2024-12-09 | 30 | -13.01 | -0.434 | 23.3% |
| 8 | 2024-12-10 | 2025-06-07 | 32 | 1.07 | +0.033 | 43.8% |
| 9 | 2025-06-08 | 2025-12-04 | 19 | 10.85 | +0.571 | 52.6% |
| 10 | 2025-12-05 | 2026-06-02 | 23 | -9.07 | -0.394 | 21.7% |

Holdout window: 2026-06-17 to 2026-12-16 (run once on the fixed final configuration).

## Robustness checks

### Cost stress (development walk-forward)

| cost factor | trades | net R | avg R | PF | avg cost R | t-stat |
|---|---|---|---|---|---|---|
| 1.0x | 254 | -19.03 | -0.075 | 0.89 | 0.108 | -0.81 |
| 1.5x | 174 | -22.32 | -0.128 | 0.82 | 0.136 | -1.18 |
| 2.0x | 87 | -0.61 | -0.007 | 0.99 | 0.155 | -0.04 |

### Parameter sensitivity (+/-20%, development walk-forward)

| perturbation | trades | net R | avg R | PF | positive folds |
|---|---|---|---|---|---|
| min_rr -20% | 424 | -80.07 | -0.189 | 0.74 | 4 |
| k_atr & stop_floor_atr -20% | 369 | -84.42 | -0.229 | 0.71 | 2 |
| buffer_atr -20% | 254 | -18.88 | -0.074 | 0.90 | 6 |
| min_zone_strength -20% | 275 | -17.09 | -0.062 | 0.91 | 5 |
| min_target_strength -20% | 255 | -20.92 | -0.082 | 0.88 | 6 |
| limit_offset_atr -20% | 254 | -19.06 | -0.075 | 0.89 | 6 |
| n_levels -20% | 231 | -7.24 | -0.031 | 0.95 | 4 |
| max_cost_r -20% | 220 | -27.01 | -0.123 | 0.83 | 5 |
| limit_timeout_bars -20% | 248 | -15.53 | -0.063 | 0.91 | 6 |
| stop_slippage_mult -20% | 254 | -17.18 | -0.068 | 0.90 | 6 |
| max_holding_bars -20% | 256 | -17.45 | -0.068 | 0.90 | 5 |
| left/right -20% | 231 | -32.74 | -0.142 | 0.81 | 4 |
| tol_atr -20% | 276 | -56.94 | -0.206 | 0.73 | 5 |
| slippage_atr_frac -20% | 261 | -22.10 | -0.085 | 0.88 | 6 |
| min_rr +20% | 156 | -36.74 | -0.236 | 0.70 | 3 |
| k_atr & stop_floor_atr +20% | 174 | -23.43 | -0.135 | 0.81 | 3 |
| buffer_atr +20% | 253 | -17.89 | -0.071 | 0.90 | 6 |
| min_zone_strength +20% | 237 | -21.83 | -0.092 | 0.87 | 3 |
| min_target_strength +20% | 254 | -25.69 | -0.101 | 0.86 | 4 |
| limit_offset_atr +20% | 254 | -19.00 | -0.075 | 0.89 | 6 |
| n_levels +20% | 262 | -11.58 | -0.044 | 0.94 | 6 |
| max_cost_r +20% | 274 | -34.06 | -0.124 | 0.83 | 6 |
| limit_timeout_bars +20% | 261 | -22.76 | -0.087 | 0.88 | 6 |
| stop_slippage_mult +20% | 254 | -20.89 | -0.082 | 0.89 | 6 |
| max_holding_bars +20% | 252 | -18.47 | -0.073 | 0.90 | 4 |
| left/right +20% | 251 | -14.86 | -0.059 | 0.92 | 6 |
| tol_atr +20% | 250 | -17.96 | -0.072 | 0.89 | 5 |
| slippage_atr_frac +20% | 251 | -20.91 | -0.083 | 0.88 | 6 |

### Monte Carlo bootstrap (development trades, 2000 resamples)

| metric | value |
|---|---|
| runs | 2000 |
| median net R | -20.47 |
| 5th percentile net R | -58.11 |
| 95th percentile net R | 19.26 |
| 5th percentile return (1% risk) | -45.49% |
| median max DD % (1% risk) | 31.38% |
| 95th percentile max DD % | 49.68% |
| probability of ruin (final equity < 50%) | 0.023 |

### Statistical significance

- Mean-R t-statistic: -0.81 (one-sided p = 0.790).
- Multiple-testing haircut with N = 100 configurations tried: Bonferroni p = 1.000; a positive result would need t >= 3.29; the expected maximum |t| under the null across 100 trials is about 3.03.

### Time stability (development trades)

Yearly:

| year | trades | net R | avg R |
|---|---|---|---|
| 2021 | 51 | 6.93 | +0.136 |
| 2022 | 50 | -14.38 | -0.288 |
| 2023 | 34 | -1.40 | -0.041 |
| 2024 | 46 | -12.86 | -0.280 |
| 2025 | 55 | 9.30 | +0.169 |
| 2026 | 18 | -6.63 | -0.368 |

Quarterly:

| quarter | trades | net R | avg R |
|---|---|---|---|
| 2021Q1 | 10 | 3.94 | +0.394 |
| 2021Q2 | 14 | 0.41 | +0.029 |
| 2021Q3 | 13 | 7.12 | +0.548 |
| 2021Q4 | 14 | -4.53 | -0.324 |
| 2022Q1 | 12 | -1.97 | -0.164 |
| 2022Q2 | 6 | -0.78 | -0.130 |
| 2022Q3 | 20 | -4.50 | -0.225 |
| 2022Q4 | 12 | -7.13 | -0.594 |
| 2023Q1 | 8 | -2.78 | -0.347 |
| 2023Q2 | 8 | 6.63 | +0.829 |
| 2023Q3 | 7 | -2.52 | -0.360 |
| 2023Q4 | 11 | -2.74 | -0.249 |
| 2024Q1 | 7 | -3.33 | -0.476 |
| 2024Q2 | 11 | -0.12 | -0.011 |
| 2024Q3 | 19 | -5.25 | -0.276 |
| 2024Q4 | 9 | -4.16 | -0.462 |
| 2025Q1 | 19 | -5.23 | -0.275 |
| 2025Q2 | 12 | 6.12 | +0.510 |
| 2025Q3 | 10 | -1.02 | -0.102 |
| 2025Q4 | 14 | 9.43 | +0.673 |
| 2026Q1 | 10 | -7.69 | -0.769 |
| 2026Q2 | 8 | 1.06 | +0.133 |

Note: several quarters have fewer than 10 trades and the sign alternates across years/quarters, so time stability is not demonstrated; the yearly totals are negative in 2022, 2023, 2024 and 2026 and positive in 2021 and 2025.

### Setup and regime breakdown (development)

By setup:

| bucket | trades | net R | avg R | win rate | PF |
|---|---|---|---|---|---|
| bounce | 254 | -19.03 | -0.075 | 35.4% | 0.89 |

By regime:

| bucket | trades | net R | avg R | win rate | PF |
|---|---|---|---|---|---|
| trend_bear | 119 | 0.66 | +0.006 | 38.7% | 1.01 |
| trend_bull | 72 | -14.71 | -0.204 | 33.3% | 0.72 |
| range | 63 | -4.98 | -0.079 | 31.7% | 0.90 |

Holdout by setup:

| bucket | trades | net R | avg R | win rate | PF |
|---|---|---|---|---|---|
| bounce | 20 | -8.88 | -0.444 | 20.0% | 0.48 |

Holdout by regime:

| bucket | trades | net R | avg R | win rate | PF |
|---|---|---|---|---|---|
| trend_bear | 8 | -8.00 | -1.000 | 0.0% | 0.00 |
| range | 7 | 2.87 | +0.410 | 42.9% | 1.62 |
| trend_bull | 5 | -3.75 | -0.750 | 20.0% | 0.17 |

### Execution realism

- Limit orders placed: 383; filled: 254; expired: 129; fill rate: 66.3%.
- Adverse selection (development): average adverse excursion over the 4 bars after entry 0.40R; median 0.25R; share >= 0.5R adverse 26.4%; share >= 1R adverse 11.4%.
- Exit reasons (dev + holdout, 274 trades): stop 174, target 57, timeout 42, end_of_data 1.
- Liquidation proximity: 0 of 274 trades flagged at 10x leverage / 0.4% maintenance margin (stop distance 0.66%-7.61% of price, median 1.36%; maximum effective leverage 1.52x).
- Lookahead audit: pivot confirmation delay, causal prefix invariance, future-shuffle invariance, HTF close-time alignment, through-only limit fills and next-bar entry are covered by `tests/test_sr_engine.py` (all passing); `tests/test_lookahead.py` also passes.

## Acceptance criteria

| criterion | result | status |
|---|---|---|
| Net expectancy >= +0.15R after all costs | dev -0.075R, holdout -0.444R | FAIL |
| Still positive at 1.5x costs | dev -0.128R | FAIL |
| Profit factor >= 1.3 | dev 0.89, holdout 0.48 | FAIL |
| Positive in >= 60% of walk-forward folds | 6/11 = 55% | FAIL |
| Average total cost < 0.15R | dev 0.108R | PASS |
| Stable plateau (neighbors similar) | k 3.0-3.5, rr 2.0-2.5 all mildly negative; best point is the edge of the plateau | WEAK |
| Result not dependent on top 5 trades | avg R ex-top-5 -0.146R | FAIL (still negative) |
| At least 300 trades in total and at least 100 in the holdout | dev 254, holdout 20, total 274 | FAIL (inconclusive sample) |
| Statistical significance after multiple testing | t=-0.81, p=0.790, Bonferroni p=1.000 (N=100); needs t>3.29 | FAIL |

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
