# S/R strategy ablation (development walk-forward)

Fixed-parameter rolling walk-forward on the development period (2020-01-01 to 6 months before the end of the downloaded data; 11 folds of 180 days, train 365 days). Entries only in test windows. Costs: Bitget USDT-M standard (maker 2 bps, taker 6 bps), ATR slippage 0.10 (2x on stop exits), 8h funding from the historical series, leverage/liquidation diagnostics at 10x. The 6-month holdout is not used here.

## Variants vs baseline

| variant | description | trades | net R | avg R | gross R | win rate | PF | max DD R | pos folds | fees R | slippage R | funding R | avg cost R | t-stat | avg R ex-top-5 | fold net R | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_market | S/R engine baseline: all setups, market entry, no filters | 2144 | -635.5 | -0.296 | -0.114 | 26.7% | 0.68 | 646.4 | 0/11 | 0.182 | 0.118 | 0.000 | 0.301 | -7.91 | -0.319 | -40.4, -36.6, -52.5, -30.0, -45.0, -73.7, -30.0, -94.6, -70.0, -77.0, -85.7 | ok |
| strength_filter_s2 | Strength filter: zone >= 2.0, target >= 1.0 | 891 | -311.8 | -0.350 | -0.188 | 26.9% | 0.61 | 314.6 | 0/11 | 0.162 | 0.113 | -0.000 | 0.275 | -6.84 | -0.380 | -22.8, -11.7, -28.6, -8.8, -21.8, -46.3, -24.3, -63.3, -23.9, -31.9, -28.4 | ok |
| strength_filter_s4 | Bounce with zone strength >= 4.0 | 591 | -207.6 | -0.351 | -0.195 | 26.6% | 0.61 | 209.3 | 1/11 | 0.157 | 0.108 | -0.001 | 0.264 | -5.59 | -0.397 | -14.7, +3.7, -12.3, -18.5, -11.1, -32.7, -23.0, -34.2, -9.9, -26.2, -28.6 | ok |
| strength_filter_s8 | Bounce with zone strength >= 8.0 | 298 | -94.6 | -0.318 | -0.169 | 28.2% | 0.63 | 96.0 | 2/11 | 0.149 | 0.098 | -0.000 | 0.247 | -3.73 | -0.380 | -8.5, +3.9, -1.6, -13.4, -4.0, -20.4, -4.5, -12.8, +2.9, -20.6, -15.8 | inconclusive (<300 trades) |
| cost_gate_010 | Cost gate max_cost_r 0.10 (bounce/sweep/breakout, s2) | 13 | -6.1 | -0.469 | -0.424 | 23.1% | 0.44 | 7.1 | 1/11 | 0.046 | 0.060 | -0.001 | 0.106 | -1.39 | -1.094 | -0.6, -2.2, +1.0, -1.1, -1.1, +0.0, -1.1, +0.0, +0.0, -1.1, +0.0 | inconclusive (<300 trades) |
| cost_gate_015 | Cost gate max_cost_r 0.15 (all setups, s2) | 110 | -6.5 | -0.059 | +0.002 | 36.4% | 0.92 | 13.8 | 6/11 | 0.063 | 0.074 | -0.003 | 0.135 | -0.43 | -0.183 | +2.2, -2.3, +1.4, -5.9, +3.1, -1.0, +4.0, -2.4, +0.2, +1.9, -7.9 | inconclusive (<300 trades) |
| cost_gate_020 | Cost gate max_cost_r 0.20 (all setups, s2) | 296 | -71.6 | -0.242 | -0.160 | 28.7% | 0.70 | 73.8 | 2/11 | 0.082 | 0.095 | -0.001 | 0.177 | -2.88 | -0.299 | -16.2, -9.2, -7.3, -2.6, +1.1, -0.9, -4.9, -6.6, -7.1, +0.7, -18.5 | inconclusive (<300 trades) |
| limit_entry_8 | Limit entry at zone edge, 8-bar timeout (all setups, s2) | 847 | -226.6 | -0.267 | -0.149 | 26.2% | 0.70 | 238.3 | 0/11 | 0.119 | 0.078 | -0.001 | 0.197 | -4.67 | -0.307 | -19.2, -4.7, -37.2, -10.9, -4.4, -47.6, -2.8, -62.6, -24.5, -6.1, -6.6 | ok |
| limit_plus_gate | Limit entry + cost gate 0.15 (all setups, s2) | 459 | -88.0 | -0.192 | -0.121 | 28.1% | 0.77 | 92.3 | 3/11 | 0.071 | 0.073 | -0.001 | 0.143 | -2.54 | -0.248 | -17.8, -3.2, -21.4, +2.8, +5.5, -4.2, -3.5, -26.7, -11.9, +1.8, -9.3 | ok |
| partial_trail | Partial 50% at 1R + breakeven + 2 ATR trail (all setups, s2) | 1369 | -420.6 | -0.307 | -0.142 | 29.7% | 0.38 | 423.2 | 0/11 | 0.165 | 0.116 | 0.000 | 0.281 | -15.57 | -0.317 | -25.0, -22.9, -38.7, -23.5, -37.0, -48.2, -37.7, -41.7, -31.4, -74.9, -39.6 | ok |
| trail_only_2atr | 2 ATR chandelier trail only (all setups, s2) | 1365 | -396.1 | -0.290 | -0.125 | 26.7% | 0.42 | 400.2 | 0/11 | 0.165 | 0.121 | -0.000 | 0.286 | -12.72 | -0.306 | -24.6, -13.4, -34.9, -20.8, -33.9, -47.6, -41.7, -43.1, -31.4, -63.9, -40.8 | ok |
| combo_core | Limit + gate + partial/trail (all setups, s2) | 657 | -113.6 | -0.173 | -0.101 | 34.4% | 0.57 | 116.2 | 0/11 | 0.072 | 0.078 | -0.000 | 0.149 | -6.31 | -0.191 | -19.7, -15.7, -9.3, -8.9, -5.4, -5.5, -10.5, -13.7, -10.6, -5.6, -8.6 | ok |
| setup_bounce | Bounce setup only (s2, market) | 847 | -316.5 | -0.374 | -0.213 | 26.2% | 0.59 | 317.3 | 0/11 | 0.160 | 0.112 | -0.000 | 0.273 | -7.20 | -0.406 | -29.3, -9.9, -24.6, -10.0, -22.5, -40.5, -25.9, -58.5, -25.1, -38.7, -31.4 | ok |
| setup_sweep | Sweep setup only (s2, market) | 361 | -157.7 | -0.437 | -0.271 | 25.2% | 0.53 | 163.1 | 1/11 | 0.163 | 0.117 | 0.002 | 0.283 | -5.69 | -0.501 | -8.2, +8.2, -19.8, -12.3, -13.2, -22.2, -5.2, -37.4, -18.7, -19.1, -9.7 | ok |
| setup_breakout | Breakout-retest setup only (s2, market) | 63 | -14.5 | -0.231 | -0.054 | 28.6% | 0.74 | 27.4 | 3/11 | 0.172 | 0.115 | 0.004 | 0.292 | -0.99 | -0.595 | +5.1, +3.3, -1.9, +0.8, -3.8, -5.6, -0.2, -5.0, -0.2, -6.7, -0.3 | inconclusive (<300 trades) |
| regime_range | Bounce s2 + range regime filter | 305 | -73.1 | -0.240 | -0.063 | 28.9% | 0.73 | 79.7 | 2/11 | 0.179 | 0.109 | -0.002 | 0.286 | -2.50 | -0.320 | -5.5, +11.0, -12.0, -3.0, +1.6, -15.5, -0.8, -15.8, -7.3, -14.1, -11.7 | ok |
| regime_trend | Bounce s2 + trend regime filter | 690 | -275.6 | -0.399 | -0.243 | 25.4% | 0.56 | 277.6 | 0/11 | 0.156 | 0.112 | 0.000 | 0.269 | -7.03 | -0.439 | -20.1, -12.6, -18.1, -15.4, -25.1, -35.7, -21.1, -44.8, -27.3, -32.7, -22.8 | ok |
| htf_bias_1h | Bounce s2 + 1H EMA bias filter | 257 | -121.0 | -0.471 | -0.310 | 22.6% | 0.50 | 121.4 | 1/11 | 0.163 | 0.110 | -0.002 | 0.271 | -5.08 | -0.567 | -9.9, -8.0, -9.2, +4.2, -1.8, -14.2, -13.4, -18.6, -14.1, -22.6, -13.4 | inconclusive (<300 trades) |
| htf_bias_4h | Bounce s2 + 4H EMA bias filter | 250 | -110.3 | -0.441 | -0.269 | 25.2% | 0.53 | 111.0 | 0/11 | 0.169 | 0.115 | 0.003 | 0.287 | -4.67 | -0.533 | -7.8, -16.9, -11.9, -4.0, -0.6, -11.7, -8.8, -7.5, -5.6, -18.9, -16.6 | inconclusive (<300 trades) |
| vol_floor_q40 | Bounce s2 + ATR% floor at dev 40th percentile | 607 | -202.5 | -0.334 | -0.219 | 26.7% | 0.61 | 205.0 | 1/11 | 0.116 | 0.111 | -0.001 | 0.226 | -5.59 | -0.374 | -29.3, -9.9, -23.1, -14.7, -5.6, -14.7, -25.4, -38.7, -15.8, +2.5, -27.8 | ok |
| vol_floor_q60 | Bounce s2 + ATR% floor at dev 60th percentile | 417 | -126.7 | -0.304 | -0.208 | 27.6% | 0.64 | 127.2 | 0/11 | 0.097 | 0.109 | -0.001 | 0.206 | -4.25 | -0.357 | -25.6, -8.5, -9.8, -4.0, -0.9, -6.8, -19.3, -21.9, -12.8, -0.8, -16.3 | ok |
| cooldown_4 | Bounce s2 + 4-bar cooldown after exit (market) | 802 | -295.9 | -0.369 | -0.208 | 25.9% | 0.59 | 296.7 | 0/11 | 0.161 | 0.112 | -0.000 | 0.273 | -6.82 | -0.404 | -22.2, -3.1, -22.1, -8.0, -25.8, -41.6, -28.2, -52.9, -22.3, -42.3, -27.4 | ok |
| max_trades_day_3 | Bounce s2 + max 3 trades per UTC day (market) | 842 | -317.4 | -0.377 | -0.216 | 26.1% | 0.58 | 318.2 | 0/11 | 0.161 | 0.113 | -0.000 | 0.273 | -7.25 | -0.409 | -29.3, -10.7, -27.4, -10.0, -22.5, -40.5, -25.9, -58.1, -23.9, -39.0, -30.2 | ok |
| avoid_funding_2 | Bounce s2 + skip entries within 2 bars of 00/08/16 UTC funding | 745 | -287.1 | -0.385 | -0.222 | 25.5% | 0.58 | 287.5 | 0/11 | 0.164 | 0.112 | -0.000 | 0.275 | -6.94 | -0.423 | -26.2, -6.0, -22.1, -8.6, -18.0, -37.2, -25.1, -52.6, -17.1, -34.7, -39.4 | ok |
| final_candidate | Final candidate: bounce s2 + limit + gate 0.15 + wide stop k=3.5 | 254 | -19.0 | -0.075 | -0.013 | 35.4% | 0.89 | 39.3 | 6/11 | 0.062 | 0.046 | -0.000 | 0.108 | -0.81 | -0.146 | +4.3, +3.7, -3.9, -10.4, +2.7, -7.0, +1.7, -13.0, +1.1, +10.8, -9.1 | inconclusive (<300 trades) |

## k_ATR x min_rr grid (bounce s2 + limit entry + cost gate 0.15)

Net R (trade count) per cell. `stop_floor_atr = k_ATR`; `min_rr` is the minimum target reward/risk.

| k_ATR \ min_rr | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|
| 1.5 | -102.0 (548) | -49.4 (344) | -59.6 (221) | -38.3 (156) |
| 2.0 | -138.0 (717) | -80.9 (435) | -63.7 (278) | -29.9 (182) |
| 2.5 | -133.8 (695) | -89.7 (413) | -49.1 (253) | -21.7 (153) |
| 3.0 | -105.7 (583) | -46.2 (340) | -22.0 (191) | -22.1 (122) |
| 3.5 | -82.2 (480) | -19.0 (254) | -32.2 (141) | -15.8 (83) |

## Engine parameter grid (left/right x tolerance)

Net R (trade count) per cell from `scripts/sr_engine_grid.py` (bounce s2 + limit + gate 0.15, k_ATR 2.0), saved to `reports/sr_grid_lr_tol.csv`.

| left/right \ tol ATR | 0.5 | 0.75 | 1.0 |
|---|---|---|---|
| 3 | -44.1 (427) | -42.2 (406) | -59.0 (324) |
| 5 | -106.9 (482) | -80.9 (435) | -103.6 (400) |
| 8 | -90.7 (484) | -95.9 (469) | -69.2 (435) |


## Level family incremental value

See `reports/level_families.md` (generated by `scripts/sr_level_families.py`).

## Reading the ablation

- The baseline market-entry S/R engine has negative gross expectancy before costs and loses about 0.30R/trade after costs; 0 of 11 folds are positive.
- The strength filter, regime/HTF/vol filters, partial/trailing exits, cooldown, daily cap and funding avoidance do not create a positive edge. Wider structural stops (k=3.5) and the 0.15R cost gate plus limit entries reduce costs to about 0.11R and bring gross expectancy to roughly zero, but net expectancy stays negative.
- Limit entries fill about two thirds of placed orders and improve expectancy versus market entries on the same rules; the remaining adverse selection and fees keep the result below zero.
- The final candidate (`final_candidate`) is the least-negative configuration with a meaningful sample on dev, but it still fails the acceptance criteria; the holdout is reported in `reports/final_strategy.md`.
