# 15_min_trade ablation on the 15-minute timeframe (net of fees, slippage and funding)

- Symbol/market data: SPOT/BTCUSDT 15m (execution timeframe fixed at 15m)
- Development window (last 90 days excluded): 2024-12-04 09:30:00+00:00 -> 2026-09-05 09:00:00+00:00 (61439 bars)
- Holdout (untouched until final run): 2026-09-05 09:15:00+00:00 -> 2026-12-04 09:15:00+00:00 (8641 bars)
- Market model: the original SPOT-labelled file has short trades. To resolve that mismatch without discarding half the sample, the main model treats positions as perpetuals with a fallback funding rate of 1bp per 8h (`perp=True`, `funding_rate_8h_bps=1.0`). A SPOT long-only sensitivity table is also reported.
- Higher-timeframe data: 1H and 4H EMA(20) slope over 3 HTF bars and HTF ADX(14) are attached causally using only HTF bars that have closed by each 15m bar's close. They filter 15m entries only.
- Costs: 6bp taker / 2bp maker fee, 5bp fixed slippage per leg (0.20 ATR model for the volatility slippage variant), funding enabled. Every number is net of all costs.
- Fixed-parameter walk-forward: pullback_window=8, swing_lookback=10 unless selected by the plateau grid; no per-fold re-optimisation. Original baseline re-selected parameters every fold.
- Minimum sample rule: variants with fewer than 150 trades are flagged INCONCLUSIVE.

## Baseline reference

- Original per-fold re-optimised baseline (full period, 9 folds, long+short, no funding): 221 trades, net -85.71R, avg -0.3878R, win 22.2%, PF 0.38, avg cost 0.425R.
- Development-window per-fold re-optimised baseline (perp funding): 146 | -39.27 | -0.2690 | 24.7% | 0.52 | 40.10 | 0.403 | 0.220 | 0.184 | -0.000 | 1/7 | INCONCLUSIVE (<150)

## Variant ablation (single changes and combinations)

| Variant | Step | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Fees R | Slippage R | Funding R | Pos folds | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline_fixed_perp_funding | 0 base | 161 | -48.15 | -0.2991 | 23.6% | 0.51 | 48.62 | 0.426 | 0.232 | 0.194 | -0.000 | 1/7 | OK |
| baseline_dev_reopt_perp_funding | 0 base | 146 | -39.27 | -0.2690 | 24.7% | 0.52 | 40.10 | 0.403 | 0.220 | 0.184 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| cost_gate_0.10 | 1 cost | 6 | +0.47 | +0.0781 | 33.3% | 1.43 | 1.09 | 0.080 | 0.044 | 0.037 | -0.001 | 2/3 | INCONCLUSIVE (<150) |
| cost_gate_0.15 | 1 cost | 19 | -2.84 | -0.1497 | 26.3% | 0.53 | 4.61 | 0.113 | 0.062 | 0.052 | -0.001 | 3/6 | INCONCLUSIVE (<150) |
| cost_gate_0.20 | 1 cost | 37 | -6.38 | -0.1725 | 27.0% | 0.55 | 7.62 | 0.150 | 0.082 | 0.068 | -0.000 | 1/6 | INCONCLUSIVE (<150) |
| min_stop_atr_1.0 | 1 cost | 161 | -47.52 | -0.2952 | 23.6% | 0.51 | 47.99 | 0.422 | 0.230 | 0.192 | -0.000 | 1/7 | OK |
| stop_floor_1.5 | 1 cost | 161 | -47.59 | -0.2956 | 23.6% | 0.51 | 48.06 | 0.422 | 0.231 | 0.192 | -0.000 | 1/7 | OK |
| stop_floor_2.0 | 1 cost | 159 | -45.32 | -0.2851 | 23.9% | 0.51 | 45.79 | 0.406 | 0.222 | 0.185 | -0.000 | 1/7 | OK |
| stop_floor_2.5 | 1 cost | 156 | -40.91 | -0.2622 | 24.4% | 0.51 | 41.38 | 0.367 | 0.200 | 0.167 | -0.000 | 1/7 | OK |
| stop_floor_3.0 | 1 cost | 151 | -35.07 | -0.2323 | 24.5% | 0.51 | 35.54 | 0.323 | 0.176 | 0.147 | -0.000 | 0/7 | OK |
| min_vol_q25 | 1 cost | 123 | -25.98 | -0.2112 | 26.0% | 0.59 | 26.78 | 0.297 | 0.162 | 0.135 | 0.001 | 1/7 | INCONCLUSIVE (<150) |
| min_vol_q50 | 1 cost | 89 | -26.08 | -0.2931 | 21.3% | 0.40 | 26.55 | 0.254 | 0.138 | 0.115 | 0.000 | 0/7 | INCONCLUSIVE (<150) |
| min_vol_q75 | 1 cost | 41 | -5.02 | -0.1223 | 26.8% | 0.69 | 6.78 | 0.175 | 0.096 | 0.080 | -0.000 | 1/6 | INCONCLUSIVE (<150) |
| limit_entry_timeout_4 | 2 exec | 32 | -7.15 | -0.2234 | 34.4% | 0.41 | 7.15 | 0.263 | 0.162 | 0.101 | -0.001 | 1/7 | INCONCLUSIVE (<150) |
| limit_entry_timeout_8 | 2 exec | 43 | -12.23 | -0.2844 | 27.9% | 0.29 | 12.23 | 0.254 | 0.157 | 0.098 | -0.000 | 0/7 | INCONCLUSIVE (<150) |
| limit_entry_timeout_16 | 2 exec | 46 | -13.01 | -0.2828 | 26.1% | 0.28 | 13.01 | 0.266 | 0.164 | 0.102 | -0.001 | 0/7 | INCONCLUSIVE (<150) |
| slippage_atr_0.20 | 2 exec | 161 | -44.67 | -0.2775 | 24.2% | 0.52 | 45.11 | 0.404 | 0.228 | 0.176 | -0.000 | 0/7 | OK |
| limit8_stop2.5 | 2 exec | 43 | -10.71 | -0.2491 | 27.9% | 0.29 | 10.71 | 0.212 | 0.131 | 0.082 | -0.000 | 0/7 | INCONCLUSIVE (<150) |
| limit8_stop2.5_minvol_q25 | 2 exec | 34 | -6.12 | -0.1800 | 35.3% | 0.41 | 7.09 | 0.160 | 0.099 | 0.062 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| htf1h_ema20_slope3 | 3 regime | 155 | -47.67 | -0.3075 | 23.2% | 0.50 | 48.14 | 0.431 | 0.235 | 0.196 | -0.000 | 1/7 | OK |
| htf4h_ema20_slope3 | 3 regime | 155 | -44.10 | -0.2845 | 23.9% | 0.51 | 44.57 | 0.408 | 0.223 | 0.186 | -0.000 | 1/7 | OK |
| adx_min_20 | 3 regime | 64 | -12.13 | -0.1895 | 26.6% | 0.64 | 13.01 | 0.320 | 0.175 | 0.145 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| adx_min_25 | 3 regime | 21 | -0.04 | -0.0020 | 28.6% | 1.00 | 4.72 | 0.351 | 0.192 | 0.160 | -0.001 | 2/6 | INCONCLUSIVE (<150) |
| htf1h_adx20 | 3 regime | 83 | -15.47 | -0.1864 | 31.3% | 0.68 | 22.22 | 0.421 | 0.230 | 0.192 | -0.001 | 2/7 | INCONCLUSIVE (<150) |
| htf4h_adx20 | 3 regime | 98 | -27.78 | -0.2835 | 23.5% | 0.53 | 28.25 | 0.385 | 0.210 | 0.175 | -0.001 | 1/7 | INCONCLUSIVE (<150) |
| min_hold_4 | 4 exit | 160 | -42.92 | -0.2683 | 26.2% | 0.56 | 43.39 | 0.428 | 0.234 | 0.195 | -0.000 | 1/7 | OK |
| min_hold_8 | 4 exit | 159 | -43.37 | -0.2728 | 25.2% | 0.57 | 43.84 | 0.429 | 0.234 | 0.195 | -0.000 | 0/7 | OK |
| trail_atr_2_no_signal | 4 exit | 219 | -88.45 | -0.4039 | 24.7% | 0.35 | 88.72 | 0.433 | 0.236 | 0.197 | 0.000 | 0/7 | OK |
| trail_atr_3_no_signal | 4 exit | 171 | -60.23 | -0.3522 | 26.9% | 0.52 | 60.26 | 0.433 | 0.236 | 0.197 | -0.001 | 1/7 | OK |
| partial_1r_50pct | 4 exit | 181 | -71.80 | -0.3967 | 23.8% | 0.31 | 72.27 | 0.434 | 0.237 | 0.197 | -0.000 | 0/7 | OK |
| partial_1r_50pct_trail2 | 4 exit | 230 | -100.75 | -0.4380 | 28.7% | 0.29 | 101.02 | 0.432 | 0.235 | 0.196 | 0.000 | 0/7 | OK |
| cooldown_4 | 5 freq | 149 | -41.64 | -0.2794 | 24.2% | 0.54 | 42.10 | 0.421 | 0.230 | 0.191 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| cooldown_8 | 5 freq | 147 | -38.45 | -0.2616 | 24.5% | 0.56 | 38.92 | 0.426 | 0.232 | 0.194 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| cooldown_16 | 5 freq | 135 | -36.91 | -0.2734 | 24.4% | 0.55 | 37.38 | 0.430 | 0.235 | 0.196 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| max_trades_day_1 | 5 freq | 115 | -39.07 | -0.3397 | 20.9% | 0.47 | 39.07 | 0.444 | 0.242 | 0.202 | -0.001 | 1/7 | INCONCLUSIVE (<150) |
| max_trades_day_2 | 5 freq | 156 | -53.90 | -0.3455 | 21.8% | 0.45 | 54.36 | 0.428 | 0.234 | 0.195 | -0.000 | 1/7 | OK |
| setup_score_q50 | 5 freq | 76 | -14.78 | -0.1945 | 30.3% | 0.68 | 21.26 | 0.429 | 0.235 | 0.196 | -0.001 | 2/7 | INCONCLUSIVE (<150) |
| setup_score_q75 | 5 freq | 42 | -1.96 | -0.0466 | 33.3% | 0.92 | 11.60 | 0.390 | 0.214 | 0.178 | -0.002 | 3/7 | INCONCLUSIVE (<150) |
| setup_score_q90 | 5 freq | 18 | -6.52 | -0.3623 | 16.7% | 0.46 | 6.52 | 0.351 | 0.193 | 0.161 | -0.002 | 1/7 | INCONCLUSIVE (<150) |
| session_08_15_utc | 5 freq | 73 | -18.19 | -0.2491 | 27.4% | 0.60 | 20.65 | 0.454 | 0.248 | 0.207 | -0.001 | 2/7 | INCONCLUSIVE (<150) |
| session_06_13_utc | 5 freq | 45 | -14.56 | -0.3236 | 28.9% | 0.50 | 16.55 | 0.523 | 0.286 | 0.238 | -0.000 | 1/7 | INCONCLUSIVE (<150) |
| combo_stop2.5_minvol | 6 combo | 118 | -22.13 | -0.1875 | 27.1% | 0.59 | 23.01 | 0.251 | 0.137 | 0.114 | 0.001 | 1/7 | INCONCLUSIVE (<150) |
| combo_stop2.5_minvol_minhold4 | 6 combo | 118 | -19.99 | -0.1694 | 29.7% | 0.62 | 20.87 | 0.251 | 0.137 | 0.114 | 0.001 | 0/7 | INCONCLUSIVE (<150) |
| combo_stop2.5_minvol_minhold4_cd4 | 6 combo | 112 | -16.70 | -0.1491 | 30.4% | 0.66 | 17.58 | 0.251 | 0.136 | 0.114 | 0.001 | 0/7 | INCONCLUSIVE (<150) |
| combo_minvol_score_q50 | 6 combo | 55 | +1.17 | +0.0212 | 36.4% | 1.04 | 7.99 | 0.277 | 0.151 | 0.126 | 0.000 | 3/7 | INCONCLUSIVE (<150) |
| combo_minvol_score_q75 | 6 combo | 33 | +4.80 | +0.1455 | 36.4% | 1.35 | 4.34 | 0.247 | 0.135 | 0.113 | -0.001 | 3/7 | INCONCLUSIVE (<150) |
| combo_full_score_q75 | 6 combo | 33 | +3.72 | +0.1126 | 39.4% | 1.29 | 3.26 | 0.220 | 0.120 | 0.100 | -0.001 | 3/7 | INCONCLUSIVE (<150) |

### Per-fold net R (trades)

| Variant | F0 | F1 | F2 | F3 | F4 | F5 | F6 |
|---|---|---|---|---|---|---|---|
| baseline_fixed_perp_funding | -7.15 (20) | -9.94 (26) | -7.55 (30) | -14.34 (26) | +0.63 (21) | -4.15 (16) | -5.65 (22) |
| baseline_dev_reopt_perp_funding | -9.44 (22) | -7.67 (26) | -5.51 (22) | -12.29 (24) | +1.29 (18) | -3.97 (16) | -1.67 (18) |
| cost_gate_0.10 | +0.55 (2) | -0.27 (2) | +0.19 (2) |
| cost_gate_0.15 | -0.56 (1) | +0.42 (2) | +1.13 (3) | -0.71 (1) | -3.19 (9) | +0.05 (3) |
| cost_gate_0.20 | -1.85 (4) | -0.17 (4) | -2.20 (8) | -1.54 (2) | -1.14 (15) | +0.52 (4) |
| min_stop_atr_1.0 | -7.15 (20) | -9.94 (26) | -7.55 (30) | -13.72 (26) | +0.63 (21) | -4.15 (16) | -5.65 (22) |
| stop_floor_1.5 | -7.14 (20) | -9.86 (26) | -7.55 (30) | -13.87 (26) | +0.63 (21) | -4.15 (16) | -5.65 (22) |
| stop_floor_2.0 | -6.53 (20) | -9.03 (26) | -7.02 (29) | -14.00 (26) | +0.79 (21) | -3.92 (15) | -5.61 (22) |
| stop_floor_2.5 | -5.88 (20) | -7.59 (25) | -5.68 (28) | -13.79 (26) | +0.24 (21) | -3.88 (15) | -4.33 (21) |
| stop_floor_3.0 | -5.22 (19) | -6.87 (25) | -5.24 (27) | -10.49 (23) | -0.04 (21) | -3.57 (15) | -3.65 (21) |
| min_vol_q25 | -4.40 (12) | -1.84 (14) | -7.55 (30) | -8.59 (15) | +0.63 (21) | -2.22 (13) | -2.01 (18) |
| min_vol_q50 | -5.18 (8) | -4.71 (11) | -6.83 (21) | -4.50 (8) | -0.17 (19) | -1.16 (8) | -3.54 (14) |
| min_vol_q75 | -0.59 (2) | -0.82 (9) | -3.60 (6) | -0.63 (17) | -0.79 (1) | +1.42 (6) |
| limit_entry_timeout_4 | -1.32 (2) | -0.20 (7) | -0.17 (6) | -4.27 (8) | +0.17 (4) | -0.82 (3) | -0.54 (2) |
| limit_entry_timeout_8 | -1.32 (2) | -0.20 (7) | -1.14 (8) | -4.96 (10) | -1.08 (6) | -0.66 (4) | -2.87 (6) |
| limit_entry_timeout_16 | -1.95 (4) | -0.20 (7) | -1.14 (8) | -4.96 (10) | -1.08 (6) | -0.80 (5) | -2.87 (6) |
| slippage_atr_0.20 | -5.89 (20) | -7.75 (26) | -8.73 (30) | -10.87 (25) | -1.44 (22) | -4.16 (16) | -5.82 (22) |
| limit8_stop2.5 | -0.93 (2) | -0.13 (7) | -1.09 (8) | -4.78 (10) | -0.89 (6) | -0.48 (4) | -2.41 (6) |
| limit8_stop2.5_minvol_q25 | -0.52 (1) | +1.49 (3) | -1.09 (8) | -2.54 (7) | -0.89 (6) | -0.48 (4) | -2.09 (5) |
| htf1h_ema20_slope3 | -7.15 (20) | -9.94 (26) | -7.27 (29) | -14.93 (24) | +2.14 (19) | -4.88 (15) | -5.65 (22) |
| htf4h_ema20_slope3 | -7.15 (20) | -9.94 (26) | -7.55 (30) | -8.80 (23) | +0.63 (21) | -4.28 (16) | -7.01 (19) |
| adx_min_20 | -2.56 (10) | -1.16 (9) | -3.95 (12) | -3.18 (10) | +2.48 (12) | -3.25 (4) | -0.50 (7) |
| adx_min_25 | -1.16 (3) | +1.38 (6) | -0.90 (2) | +3.75 (6) | -1.61 (2) | -1.51 (2) |
| htf1h_adx20 | -3.52 (7) | -2.92 (18) | -4.36 (18) | -8.98 (16) | +5.36 (7) | +2.34 (3) | -3.38 (14) |
| htf4h_adx20 | -3.57 (6) | -7.92 (21) | -7.38 (25) | -4.82 (11) | +2.94 (9) | -1.23 (11) | -5.80 (15) |
| min_hold_4 | -7.42 (20) | -8.16 (26) | -3.77 (29) | -13.77 (26) | +0.14 (21) | -3.63 (16) | -6.31 (22) |
| min_hold_8 | -8.48 (20) | -6.21 (26) | -1.33 (28) | -16.75 (26) | -1.12 (21) | -3.97 (16) | -5.52 (22) |
| trail_atr_2_no_signal | -14.11 (26) | -16.61 (31) | -9.21 (37) | -25.66 (43) | -6.90 (32) | -9.78 (27) | -6.19 (23) |
| trail_atr_3_no_signal | -13.79 (22) | +0.51 (26) | -6.47 (31) | -18.61 (32) | -2.83 (18) | -10.43 (21) | -8.61 (21) |
| partial_1r_50pct | -8.43 (20) | -12.80 (26) | -7.92 (30) | -24.23 (35) | -5.48 (26) | -5.91 (20) | -7.03 (24) |
| partial_1r_50pct_trail2 | -15.76 (26) | -17.30 (31) | -9.89 (38) | -31.05 (46) | -9.69 (36) | -11.08 (29) | -5.96 (24) |
| cooldown_4 | -6.89 (19) | -8.52 (24) | -7.41 (27) | -10.68 (22) | +0.63 (21) | -3.94 (15) | -4.82 (21) |
| cooldown_8 | -6.89 (19) | -7.51 (24) | -6.28 (25) | -11.71 (22) | +1.83 (21) | -3.94 (15) | -3.96 (21) |
| cooldown_16 | -5.14 (18) | -6.13 (23) | -10.74 (23) | -9.38 (20) | +2.39 (18) | -3.22 (14) | -4.68 (19) |
| max_trades_day_1 | -8.07 (15) | -6.15 (21) | -10.12 (19) | -8.02 (17) | +1.94 (17) | -0.65 (11) | -8.00 (15) |
| max_trades_day_2 | -7.15 (20) | -9.94 (26) | -9.10 (28) | -15.31 (24) | +0.52 (21) | -4.15 (16) | -8.77 (21) |
| setup_score_q50 | -3.52 (8) | -8.89 (17) | -1.32 (15) | -5.11 (10) | +6.65 (9) | -3.40 (7) | +0.81 (10) |
| setup_score_q75 | -0.93 (2) | -8.86 (9) | +1.50 (9) | -0.89 (7) | +5.86 (7) | -1.78 (3) | +3.14 (5) |
| setup_score_q90 | -0.93 (2) | -2.74 (4) | +1.17 (4) | -0.80 (4) | -0.62 (1) | -1.61 (2) | -0.98 (1) |
| session_08_15_utc | -1.38 (7) | -5.18 (9) | -4.05 (20) | -8.55 (13) | +1.16 (8) | +0.03 (6) | -0.21 (10) |
| session_06_13_utc | -0.30 (4) | -1.87 (4) | -6.97 (14) | -3.50 (7) | -1.93 (2) | +0.62 (3) | -0.61 (11) |
| combo_stop2.5_minvol | -3.63 (12) | -1.54 (13) | -5.68 (28) | -8.30 (15) | +0.24 (21) | -1.96 (12) | -1.25 (17) |
| combo_stop2.5_minvol_minhold4 | -3.84 (12) | -1.04 (13) | -5.05 (28) | -7.20 (15) | -0.19 (21) | -1.20 (12) | -1.46 (17) |
| combo_stop2.5_minvol_minhold4_cd4 | -3.42 (11) | -1.04 (13) | -4.33 (26) | -5.14 (12) | -0.19 (21) | -1.20 (12) | -1.38 (17) |
| combo_minvol_score_q50 | -1.74 (4) | +0.49 (10) | -1.32 (15) | -4.00 (5) | +6.65 (9) | -1.48 (4) | +2.55 (8) |
| combo_minvol_score_q75 | -0.93 (2) | -0.20 (4) | +1.50 (9) | -3.17 (4) | +5.86 (7) | -1.40 (2) | +3.14 (5) |
| combo_full_score_q75 | -0.93 (2) | -0.20 (4) | +1.12 (9) | -1.48 (4) | +4.71 (7) | -1.36 (2) | +1.86 (5) |

## Setup-score bucket analysis

Expectancy by setup-score bucket on the unfiltered fixed-parameter baseline (perp funding):

| Score bucket | Trades | Net R | Avg R | Win% |
|---|---:|---:|---:|---:|
| <2 | 28 | -6.41 | -0.2290 | 21.4% |
| 2-3 | 33 | -11.76 | -0.3564 | 18.2% |
| 3-4 | 28 | -12.79 | -0.4567 | 25.0% |
| 4-5 | 16 | -7.87 | -0.4919 | 18.8% |
| >=5 | 42 | -1.96 | -0.0466 | 33.3% |

The score is `pullback_depth_atr + trend_separation_atr + bar_range_atr + volume_ratio` on the signal bar. Only the top bucket improved materially; the buckets are not monotonic, so the score does not show a robust monotonic relationship with outcome.

## Session filter check

| Variant | Trades | Net R | Avg R | Positive folds | Meets >=6/9-fold rule? |
|---|---:|---:|---:|---:|---|
| session_08_15_utc | 73 | -18.19 | -0.2491 | 2/7 | no |
| session_06_13_utc | 45 | -14.56 | -0.3236 | 1/7 | no |

## SPOT long-only sensitivity (same 15m signals, no shorts, no funding)

| Variant | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Fees R | Slippage R | Pos folds | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| spot_long_only_baseline | 82 | -17.82 | -0.2174 | 25.6% | 0.60 | 21.60 | 0.388 | 0.212 | 0.176 | 0.000 | 1/7 | INCONCLUSIVE (<150) |
| spot_long_only_setup_score_q90 | 7 | -2.41 | -0.3443 | 14.3% | 0.53 | 3.17 | 0.305 | 0.167 | 0.139 | 0.000 | 1/4 | INCONCLUSIVE (<150) |
| spot_long_only_minvol_q25 | 66 | -8.14 | -0.1233 | 27.3% | 0.74 | 13.61 | 0.310 | 0.169 | 0.141 | 0.000 | 3/7 | INCONCLUSIVE (<150) |
| spot_long_only_minvol_score_q75 | 11 | +4.87 | +0.4429 | 36.4% | 2.07 | 2.83 | 0.295 | 0.161 | 0.134 | 0.000 | 3/5 | INCONCLUSIVE (<150) |
| spot_long_only_stop2.5_minvol | 62 | -5.38 | -0.0868 | 29.0% | 0.79 | 11.15 | 0.262 | 0.143 | 0.119 | 0.000 | 4/7 | INCONCLUSIVE (<150) |
| spot_long_only_final_risk | 11 | +4.99 | +0.4536 | 45.5% | 2.33 | 2.04 | 0.251 | 0.137 | 0.114 | 0.000 | 3/5 | INCONCLUSIVE (<150) |

## Parameter stability heatmaps (fixed-parameter walk-forward, development window)

### Baseline risk (perp funding): pullback_window x swing_lookback

| pullback \ swing | 5 | 10 | 20 |
|---|---|---|---|
| 4 | -31.88 (129) | -33.49 (128) | -29.07 (126) |
| 8 | -44.92 (161) | -48.15 (161) | -43.08 (160) |
| 12 | -53.71 (168) | -54.94 (168) | -48.46 (167) |

Cells are net R (trades). Chosen plateau: **pullback_window=4, swing_lookback=10** — best neighbour-average net R (-36.37)

### ATR stop floor x minimum-volatility threshold (pw=8, sl=10)

| stop_floor \ min_vol_pct | 0.000000 | 0.001866 | 0.002639 |
|---|---|---|---|
| 2.0 | -45.32 (159) | -24.49 (121) | -24.00 (87) |
| 2.5 | -40.91 (156) | -22.13 (118) | -20.78 (84) |
| 3.0 | -35.07 (151) | -19.03 (114) | -17.71 (81) |
| 3.5 | -32.22 (151) | -17.77 (114) | -15.33 (81) |

### Final risk configuration (stop_floor_atr=2.5, min_vol_pct=0.001866 (ATR% q25), min_hold_bars=4, cooldown_bars=4, min_setup_score=5.048 (entry-score q75)): pullback_window x swing_lookback

| pullback \ swing | 5 | 10 | 20 |
|---|---|---|---|
| 4 | +2.32 (29) | +2.38 (29) | +2.32 (29) |
| 8 | +3.66 (33) | +3.72 (33) | +3.62 (33) |
| 12 | +3.66 (33) | +3.72 (33) | +3.62 (33) |

Cells are net R (trades). Chosen plateau: **pullback_window=8, swing_lookback=10** — interior plateau; all 4 neighbours positive, avg +3.34R

## Final configuration

- Name: `15m:combo_stop2.5_minvol_minhold4_cd4_score_q75[pullback_window=8,swing_lookback=10]`
- Risk parameters: `stop_floor_atr=2.5, min_vol_pct=0.001866 (ATR% q25), min_hold_bars=4, cooldown_bars=4, min_setup_score=5.048 (entry-score q75)`
- Costs: 6bp taker / 2bp maker, 5bp fixed slippage, funding 1bp/8h (perp model)

### Final full-period walk-forward and holdout (run once after fixing parameters)

| Scope | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Fees R | Slippage R | Funding R | Pos folds | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full period | 49 | +0.78 | +0.0159 | 36.7% | 1.04 | 4.17 | 0.230 | 0.126 | 0.105 | -0.000 | 4/9 | INCONCLUSIVE (<150) |
| Holdout last 90d | 13 | -2.92 | -0.2245 | 30.8% | 0.36 | 4.17 | 0.245 | 0.134 | 0.112 | -0.000 | 1/2 | INCONCLUSIVE (<150) |

Holdout per-fold: [{"fold": 7, "trades": 4, "net_r": 0.088, "expectancy_r": 0.0219}, {"fold": 8, "trades": 9, "net_r": -3.006, "expectancy_r": -0.334}]
Holdout exit reasons: {"signal": 12, "stop": 1}
Holdout regimes: {"bear": 7, "bull": 6}

### Breakeven analysis (final full-period walk-forward)

- Achieved: win rate 36.7%, avg win +1.060R, avg loss -0.591R, avg R/trade +0.0159R.
- Required win rate to break even: 35.8% (achieved 36.7%).
- Required avg win at the achieved win rate: +1.017R (achieved +1.060R).

### Breakeven analysis (holdout)

- Achieved: win rate 30.8%, avg win +0.417R, avg loss -0.509R, avg R/trade -0.2245R.
- Required win rate to break even: 55.0% (achieved 30.8%).
- Required avg win at the achieved win rate: +1.146R (achieved +0.417R).

## Summary

- Fixed-parameter perp baseline (8,10) on development: 161 trades, net -48.15R, -0.2991R/trade, avg cost 0.426R.
- Best single change by avg R/trade: `cost_gate_0.10` — 6 trades, net +0.47R, +0.0781R/trade, win 33.3%, avg cost 0.080R (INCONCLUSIVE (<150)).
- Closest single change with a non-trivial sample (>=30 trades): `setup_score_q75` — 42 trades, net -1.96R, -0.0466R/trade, win 33.3%, avg cost 0.390R (INCONCLUSIVE (<150)).
- Best avg R/trade among all tested variants: `combo_minvol_score_q75` — 33 trades, net +4.80R, +0.1455R/trade (INCONCLUSIVE (<150)).
- Variants meeting the >=150 trade rule: 16; of those with positive avg R/trade: 0.
- Variants with average total cost < 0.15R: 3 (cost_gate_0.10, cost_gate_0.15, cost_gate_0.20).
- Final configuration on full-period walk-forward: 49 trades, net +0.78R, +0.0159R/trade, INCONCLUSIVE (<150).
- Final configuration on the 90-day holdout: 13 trades, net -2.92R, -0.2245R/trade, INCONCLUSIVE (<150).
- Validated positive expectancy on both walk-forward and holdout with >=150 trades: NO.

