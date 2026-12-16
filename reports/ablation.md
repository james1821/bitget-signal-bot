# 15_min_trade ablation (walk-forward, net of fees and slippage)

- Symbol/market: SPOT/BTCUSDT SPOT
- 15m development window: 2024-12-04 09:30:00+00:00 -> 2026-09-05 09:00:00+00:00
- Final-timeframe (1H) development window: 2018-07-24 17:00:00+00:00 -> 2026-09-11 13:00:00+00:00
- Holdout (untouched until final run): 2026-09-11 14:00:00+00:00 -> 2026-12-10 14:00:00+00:00
- Fixed parameters for single-change variants: pullback_window=8, swing_lookback=10. Original baseline re-selected parameters per fold.
- Costs: 6bp taker / 2bp maker fee, 5bp fixed slippage (0.20 ATR model for the volatility-slippage variant), funding enabled (0 because SPOT has no funding column).
- SPOT cannot be shorted; all new variants are long-only. The original baseline and the fixed-parameter baseline are shown long+short for reference.

## 15m variants

| Variant | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Pos folds | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline_full_reopt_original | 221 | -85.71 | -0.3878 | 22.2% | 0.38 | 86.46 | 0.425 | 1/9 | OK |
| baseline_dev_reopt | 146 | -39.33 | -0.2694 | 24.7% | 0.52 | 40.19 | 0.404 | 1/7 | INCONCLUSIVE (<150) |
| baseline_old_long_short | 161 | -48.19 | -0.2993 | 23.6% | 0.51 | 48.66 | 0.426 | 1/7 | OK |
| spot_long_only | 82 | -17.82 | -0.2174 | 25.6% | 0.60 | 21.60 | 0.388 | 1/7 | INCONCLUSIVE (<150) |
| cost_gate_max_0.15 | 5 | -1.40 | -0.2807 | 0.0% | 0.00 | 1.40 | 0.118 | 0/3 | INCONCLUSIVE (<150) |
| min_stop_pct_0.0044 | 71 | -18.03 | -0.2539 | 22.5% | 0.52 | 20.47 | 0.311 | 1/7 | INCONCLUSIVE (<150) |
| min_stop_atr_1.0 | 82 | -17.21 | -0.2098 | 25.6% | 0.61 | 20.98 | 0.381 | 1/7 | INCONCLUSIVE (<150) |
| min_hold_bars_4 | 82 | -15.06 | -0.1836 | 29.3% | 0.65 | 18.84 | 0.388 | 1/7 | INCONCLUSIVE (<150) |
| min_hold_bars_8 | 82 | -15.74 | -0.1920 | 28.1% | 0.66 | 19.92 | 0.388 | 1/7 | INCONCLUSIVE (<150) |
| trail_atr_2 | 108 | -31.78 | -0.2943 | 26.9% | 0.48 | 34.99 | 0.391 | 0/7 | INCONCLUSIVE (<150) |
| trail_atr_3 | 88 | -34.18 | -0.3884 | 31.8% | 0.41 | 35.09 | 0.391 | 0/7 | INCONCLUSIVE (<150) |
| limit_entry_timeout_8 | 20 | -4.18 | -0.2090 | 35.0% | 0.37 | 4.18 | 0.220 | 1/6 | INCONCLUSIVE (<150) |
| limit_entry_timeout_4 | 15 | -2.39 | -0.1593 | 40.0% | 0.49 | 2.53 | 0.225 | 2/6 | INCONCLUSIVE (<150) |
| slippage_atr_0.20 | 82 | -18.25 | -0.2225 | 25.6% | 0.59 | 22.33 | 0.393 | 1/7 | INCONCLUSIVE (<150) |
| regime_htf_4h_ema20 | 80 | -16.08 | -0.2011 | 26.2% | 0.62 | 19.86 | 0.393 | 1/7 | INCONCLUSIVE (<150) |
| min_vol_pct_0.002 | 64 | -9.91 | -0.1549 | 25.0% | 0.69 | 14.92 | 0.301 | 3/7 | INCONCLUSIVE (<150) |
| regime_htf_plus_min_vol | 62 | -8.18 | -0.1319 | 25.8% | 0.73 | 13.05 | 0.304 | 3/7 | INCONCLUSIVE (<150) |
| cooldown_bars_4 | 76 | -15.32 | -0.2016 | 26.3% | 0.63 | 19.72 | 0.383 | 1/7 | INCONCLUSIVE (<150) |
| cooldown_bars_8 | 75 | -13.08 | -0.1744 | 28.0% | 0.67 | 17.81 | 0.392 | 1/7 | INCONCLUSIVE (<150) |
| cooldown_bars_16 | 69 | -13.07 | -0.1894 | 29.0% | 0.65 | 19.61 | 0.395 | 2/7 | INCONCLUSIVE (<150) |
| cost_gate_plus_min_hold4 | 5 | -1.40 | -0.2807 | 0.0% | 0.00 | 1.40 | 0.118 | 0/3 | INCONCLUSIVE (<150) |
| cost_gate_plus_cooldown4 | 5 | -1.40 | -0.2807 | 0.0% | 0.00 | 1.40 | 0.118 | 0/3 | INCONCLUSIVE (<150) |
| cost_gate_minhold4_cooldown4 | 5 | -1.40 | -0.2807 | 0.0% | 0.00 | 1.40 | 0.118 | 0/3 | INCONCLUSIVE (<150) |

### Per-fold net R (trades)

| Variant | F0 | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 |
|---|---|---|---|---|---|---|---|---|---|
| baseline_full_reopt_original | -9.45 (22) | -7.75 (26) | -5.49 (22) | -12.35 (24) | +1.29 (18) | -3.93 (16) | -1.66 (18) | -19.34 (29) | -27.04 (46) |
| baseline_dev_reopt | -9.45 (22) | -7.75 (26) | -5.49 (22) | -12.35 (24) | +1.29 (18) | -3.93 (16) | -1.66 (18) |
| baseline_old_long_short | -7.15 (20) | -10.01 (26) | -7.52 (30) | -14.40 (26) | +0.64 (21) | -4.11 (16) | -5.64 (22) |
| spot_long_only | +1.98 (9) | -8.87 (12) | -0.85 (15) | -4.55 (10) | -2.57 (12) | -0.70 (11) | -2.26 (13) |
| cost_gate_max_0.15 | -0.56 (1) | -0.72 (3) | -0.13 (1) |
| min_stop_pct_0.0044 | +0.39 (8) | -5.33 (7) | -0.85 (15) | -7.25 (8) | -2.57 (12) | -1.33 (10) | -1.08 (11) |
| min_stop_atr_1.0 | +1.98 (9) | -8.87 (12) | -0.85 (15) | -3.93 (10) | -2.57 (12) | -0.70 (11) | -2.26 (13) |
| min_hold_bars_4 | +1.98 (9) | -6.85 (12) | -0.85 (15) | -2.83 (10) | -2.57 (12) | -1.05 (11) | -2.90 (13) |
| min_hold_bars_8 | +1.51 (9) | -4.28 (12) | -0.12 (15) | -5.69 (10) | -3.76 (12) | -0.87 (11) | -2.54 (13) |
| trail_atr_2 | -1.05 (13) | -6.88 (13) | -2.35 (19) | -8.12 (15) | -5.10 (17) | -4.99 (19) | -3.30 (12) |
| trail_atr_3 | -0.90 (12) | -6.37 (12) | -4.10 (18) | -8.22 (11) | -3.63 (9) | -5.93 (15) | -5.04 (11) |
| limit_entry_timeout_8 | -1.70 (4) | +1.58 (3) | -1.88 (3) | -0.90 (4) | -0.30 (3) | -0.98 (3) |
| limit_entry_timeout_4 | -1.70 (4) | +1.84 (2) | -1.88 (3) | +0.35 (2) | -0.47 (2) | -0.54 (2) |
| slippage_atr_0.20 | +2.25 (9) | -8.18 (12) | -1.39 (15) | -4.47 (10) | -3.31 (12) | -0.77 (11) | -2.38 (13) |
| regime_htf_4h_ema20 | +1.98 (9) | -8.19 (11) | -0.85 (15) | -4.55 (10) | -1.38 (11) | -0.83 (11) | -2.26 (13) |
| min_vol_pct_0.002 | +0.01 (6) | -2.36 (7) | -0.85 (15) | -4.79 (6) | -2.57 (12) | +0.36 (8) | +0.29 (10) |
| regime_htf_plus_min_vol | +0.01 (6) | -1.68 (6) | -0.85 (15) | -4.79 (6) | -1.38 (11) | +0.23 (8) | +0.29 (10) |
| cooldown_bars_4 | +1.98 (9) | -7.45 (10) | -2.29 (15) | -3.06 (8) | -2.57 (12) | -0.49 (10) | -1.44 (12) |
| cooldown_bars_8 | +1.98 (9) | -7.45 (10) | -0.64 (14) | -3.59 (8) | -1.58 (12) | -0.49 (10) | -1.31 (12) |
| cooldown_bars_16 | +2.85 (9) | -7.45 (10) | -3.86 (13) | -2.47 (7) | -1.47 (10) | +0.32 (9) | -0.98 (11) |
| cost_gate_plus_min_hold4 | -0.56 (1) | -0.72 (3) | -0.13 (1) |
| cost_gate_plus_cooldown4 | -0.56 (1) | -0.72 (3) | -0.13 (1) |
| cost_gate_minhold4_cooldown4 | -0.56 (1) | -0.72 (3) | -0.13 (1) |

## Timeframe comparison

| Timeframe | Variant | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Pos folds | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 15m | baseline_old_long_short | 161 | -48.19 | -0.2993 | 23.6% | 0.51 | 48.66 | 0.426 | 1/7 | OK |
| 15m | spot_long_only | 82 | -17.82 | -0.2174 | 25.6% | 0.60 | 21.60 | 0.388 | 1/7 | INCONCLUSIVE (<150) |
| 15m | cost_gate_max_0.15 | 5 | -1.40 | -0.2807 | 0.0% | 0.00 | 1.40 | 0.118 | 0/3 | INCONCLUSIVE (<150) |
| 15m | min_hold_bars_4 | 82 | -15.06 | -0.1836 | 29.3% | 0.65 | 18.84 | 0.388 | 1/7 | INCONCLUSIVE (<150) |
| 15m | trail_atr_2 | 108 | -31.78 | -0.2943 | 26.9% | 0.48 | 34.99 | 0.391 | 0/7 | INCONCLUSIVE (<150) |
| 15m | trail_atr_3 | 88 | -34.18 | -0.3884 | 31.8% | 0.41 | 35.09 | 0.391 | 0/7 | INCONCLUSIVE (<150) |
| 15m | limit_entry_timeout_8 | 20 | -4.18 | -0.2090 | 35.0% | 0.37 | 4.18 | 0.220 | 1/6 | INCONCLUSIVE (<150) |
| 15m | regime_htf_4h_ema20 | 80 | -16.08 | -0.2011 | 26.2% | 0.62 | 19.86 | 0.393 | 1/7 | INCONCLUSIVE (<150) |
| 15m | cooldown_bars_4 | 76 | -15.32 | -0.2016 | 26.3% | 0.63 | 19.72 | 0.383 | 1/7 | INCONCLUSIVE (<150) |
| 1H | baseline_old_long_short | 274 | -4.93 | -0.0180 | 33.2% | 0.95 | 16.80 | 0.173 | 18/45 | OK |
| 1H | spot_long_only | 136 | +7.11 | +0.0523 | 33.1% | 1.14 | 12.44 | 0.176 | 17/40 | INCONCLUSIVE (<150) |
| 1H | cost_gate_max_0.15 | 74 | -3.00 | -0.0405 | 31.1% | 0.85 | 7.78 | 0.099 | 15/35 | INCONCLUSIVE (<150) |
| 1H | min_hold_bars_4 | 136 | +6.84 | +0.0503 | 34.6% | 1.13 | 13.32 | 0.176 | 17/40 | INCONCLUSIVE (<150) |
| 1H | trail_atr_2 | 176 | +15.81 | +0.0898 | 34.1% | 1.24 | 15.33 | 0.176 | 16/40 | OK |
| 1H | trail_atr_3 | 137 | +17.40 | +0.1270 | 30.7% | 1.26 | 14.78 | 0.167 | 15/40 | INCONCLUSIVE (<150) |
| 1H | limit_entry_timeout_8 | 39 | +8.23 | +0.2111 | 38.5% | 1.72 | 6.22 | 0.122 | 11/25 | INCONCLUSIVE (<150) |
| 1H | regime_htf_4h_ema20 | 136 | +7.11 | +0.0523 | 33.1% | 1.14 | 12.44 | 0.176 | 17/40 | INCONCLUSIVE (<150) |
| 1H | cooldown_bars_4 | 128 | +7.66 | +0.0598 | 33.6% | 1.16 | 12.46 | 0.176 | 16/40 | INCONCLUSIVE (<150) |
| 4H | baseline_old_long_short | 60 | +1.53 | +0.0256 | 35.0% | 1.08 | 9.05 | 0.081 | 12/30 | INCONCLUSIVE (<150) |
| 4H | spot_long_only | 23 | +1.76 | +0.0767 | 30.4% | 1.26 | 6.01 | 0.068 | 4/16 | INCONCLUSIVE (<150) |
| 4H | cost_gate_max_0.15 | 23 | -1.71 | -0.0743 | 30.4% | 0.75 | 6.01 | 0.065 | 4/16 | INCONCLUSIVE (<150) |
| 4H | min_hold_bars_4 | 23 | +0.91 | +0.0397 | 30.4% | 1.12 | 6.86 | 0.068 | 4/16 | INCONCLUSIVE (<150) |
| 4H | trail_atr_2 | 28 | +8.33 | +0.2976 | 32.1% | 2.00 | 6.13 | 0.068 | 5/16 | INCONCLUSIVE (<150) |
| 4H | trail_atr_3 | 23 | +8.16 | +0.3546 | 30.4% | 1.77 | 8.70 | 0.068 | 5/16 | INCONCLUSIVE (<150) |
| 4H | limit_entry_timeout_8 | 6 | +0.35 | +0.0588 | 50.0% | 1.47 | 0.75 | 0.039 | 2/4 | INCONCLUSIVE (<150) |
| 4H | regime_htf_4h_ema20 | 16 | +3.93 | +0.2457 | 37.5% | 2.06 | 2.85 | 0.064 | 4/13 | INCONCLUSIVE (<150) |
| 4H | cooldown_bars_4 | 22 | +1.97 | +0.0893 | 31.8% | 1.29 | 5.81 | 0.066 | 4/16 | INCONCLUSIVE (<150) |

## Parameter stability heatmap (fixed-parameter walk-forward)

Cells are **net R (trades)** on the development window.

### 15m, long-only baseline config

| pullback \ swing | 5 | 10 | 20 |
|---|---|---|---|
| 4 | -12.73 (65) | -13.82 (65) | -12.62 (65) |
| 8 | -14.60 (82) | -17.82 (82) | -15.68 (82) |
| 12 | -18.71 (86) | -21.28 (86) | -18.22 (86) |

Chosen plateau parameters: **pullback_window=8, swing_lookback=10** — fallback default (no eligible cell)

### 1H, final config (trail_atr_2)

| pullback \ swing | 5 | 10 | 20 |
|---|---|---|---|
| 4 | +12.82 (115) | +12.98 (115) | +9.09 (115) |
| 8 | +15.56 (177) | +15.81 (176) | +11.39 (176) |
| 12 | +13.20 (184) | +13.86 (183) | +9.95 (183) |

Chosen plateau parameters: **pullback_window=8, swing_lookback=10** — interior plateau; all 4 neighbours positive, avg +13.45R

## Final configuration: `1H:trail_atr_2[pullback_window=8,swing_lookback=10]`

### Final full-period walk-forward (run once after fixing parameters)

| Scope | Trades | Net R | Avg R | Win% | PF | MaxDD R | Avg cost R | Pos folds | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full period | 178 | +17.08 | +0.0959 | 34.3% | 1.25 | 15.33 | 0.177 | 17/41 | OK |
| Holdout last 90d | 1 | +2.51 | +2.5117 | 100.0% | inf | 0.00 | 0.259 | 1/1 | INCONCLUSIVE (<150) |

Holdout per-fold: [{"fold": 46, "trades": 1, "net_r": 2.512, "expectancy_r": 2.5117}]
Holdout exit reasons: {"trail": 1}
Holdout regimes: {"bear": 1}

Final full-period regime breakdown: bull 137, sideways 32, bear 9.
Final full-period exit reasons: trail 170, stop 7, end_of_data 1.

## Summary — what helped, what didn't, and whether any configuration is positive

### Integrity / Step 0
- The original full-period baseline reproduced exactly: 221 trades, -85.71R, -0.3878R/trade, 22.2% win rate, PF 0.37, 1/9 positive folds.
- Look-ahead audit passed: indicators and swing stops use only closed-bar data, and signals fill on the next bar's open. `gross_r` already embeds slippage; fees are subtracted separately (`r_multiple = gross_r - fees_r - funding_r`).
- The spot/short mismatch was resolved by making every new SPOT variant long-only. The original long+short baseline is retained for reference only; short funding remains unmodelled because the stored SPOT data has no `funding_rate` column.

### 15m results (development window, 7 folds, fixed 8/10 unless noted)
- **No 15m configuration has positive net expectancy after costs.** Every long-only 15m variant is negative, and all long-only 15m variants have fewer than 150 trades on the development window (flagged inconclusive).
- **Cost gate (`max_cost_r=0.15`)** is far too strict for this strategy: it filters 82 -> 5 trades (77 filtered out), moving net R from -17.82 to -1.40 and avg cost from 0.388R to 0.118R. It removes almost all trades rather than finding an edge.
- **Minimum stop floor (`min_stop_pct=0.0044`)** filters 11 trades (82 -> 71) and slightly worsens net R (-17.82 -> -18.03). `min_stop_atr=1.0` leaves 82 trades but changes the entries selected and improves net R only to -17.21.
- **`min_hold_bars`** (4 or 8) is mildly the best 15m exit tweak: net R -17.82 -> -15.06 / -15.74, still negative and inconclusive.
- **ATR trailing exits** are worse on 15m (trail 2: -31.78R, trail 3: -34.18R) because they cut trades before the trend develops and re-enter repeatedly.
- **Limit-order entries** fill rarely (20 trades at timeout 8, 15 at timeout 4) and remain negative; maker fees and lower costs do not compensate for missed entries.
- **Volatility-scaled slippage** (0.20 ATR) is close to flat 5bp on average and changes little (-17.82 -> -18.25).
- **Regime filters** reduce losses but do not create an edge: HTF 4H EMA20 -16.08R, min-vol 0.002 -9.91R, combined -8.18R (62 trades, 3/7 positive folds).
- **Cooldown** 4/8/16 reduces churn and losses modestly (-15.32 / -13.08 / -13.07R) but stays negative and inconclusive.
- Stacking cost gate with min-hold/cooldown inherits the cost gate's 5-trade sample, so it is not evidence of an edge.
- Regime labels are populated on every trade: the long-only 15m baseline has bull 62, sideways 14, bear 6; the final 1H config has bull 137, sideways 32, bear 9.

### Timeframe test (same logic, costs fixed per trade)
- **1H is much better than 15m** because stops are wider and cost in R is lower: long-only baseline +7.11R (136 trades, inconclusive); **`trail_atr_2` +15.81R over 176 trades, avg +0.0898R, 34.1% win, PF 1.24, maxDD 15.33R, 16/40 positive folds** (meets the 150-trade threshold on the 8-year 1H history).
- 1H `trail_atr_3` gives +17.40R but only 137 trades (inconclusive); cost gate on 1H filters 136 -> 74 trades and turns +7.11R into -3.00R; cooldown 4 is +7.66R/128 trades (inconclusive).
- 4H is positive but tiny: at most 28 trades across all variants (all inconclusive).
- Caveat: 1H data starts in 2018 while 15m starts in 2024-12. Restricting 1H to the same start as 15m leaves only 19 trades (+5.48R, inconclusive); 4H leaves 2 trades. The full-history 1H edge is also concentrated in 2019 (+13.43R); 2024 and 2025 are negative (-2.47R, -3.33R) and 2026 is +1.34R. This is not a robust multi-year edge.

### Parameter stability
- 15m grid (long-only): all 9 cells are negative (-12.62R to -21.28R) and all have 65-86 trades; no cell reaches 150 trades. Chosen fallback 8/10 is only nominal.
- 1H grid (`trail_atr_2`): a stable positive plateau across pullback 8/12 x swing 5/10/20 (+9.95R to +15.81R, 176-184 trades; pullback 4 has 115 trades). Chosen **pullback_window=8, swing_lookback=10** as the interior cell with all four neighbours positive (neighbour avg +13.45R), not an isolated peak.

### Final answer
- **No 15m configuration has positive net expectancy after costs.** The only configuration with >=150 trades and positive net expectancy is the **1H long-only trailing-stop variant** (`signal_exit_enabled=False`, `trail_atr=2`, `pullback_window=8`, `swing_lookback=10`): full-period fixed-parameter walk-forward 178 trades, **+17.08R**, +0.0959R/trade, 34.3% win, PF 1.25, maxDD 15.33R, 17/41 positive folds.
- That result is **weak and not validated out-of-sample**: the untouched last-90-day holdout produced only **1 trade (+2.51R, PF inf)**, far below the 150-trade requirement, and the full-history edge is concentrated in 2019 with 2024-2025 negative. Treat it as inconclusive rather than a deployable edge; do not tune further on this sample.

