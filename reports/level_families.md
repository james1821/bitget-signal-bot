# Optional S/R level families: incremental value

Development walk-forward (11 folds, train 365d / test 180d / step 180d), fixed parameters. `bounce_s2` is a market-entry bounce at zones with strength >= 2.0; `core` adds limit entry (8 bars) and a 0.15R cost gate.

| family | strategy | trades | net R | avg R | gross R | win rate | PF | pos folds | fees R | slippage R | funding R | avg cost R | t-stat |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | bounce_s2 | 847 | -316.5 | -0.374 | -0.213 | 26.2% | 0.59 | 0/11 | 0.160 | 0.112 | -0.000 | 0.273 | -7.20 |
| base | core | 435 | -80.9 | -0.186 | -0.116 | 28.3% | 0.77 | 3/11 | 0.071 | 0.073 | -0.001 | 0.143 | -2.39 |
| round_numbers | bounce_s2 | 105 | -38.6 | -0.367 | -0.076 | 30.5% | 0.62 | 2/11 | 0.290 | 0.115 | 0.001 | 0.406 | -2.34 |
| round_numbers | core | 26 | 0.1 | +0.006 | +0.090 | 34.6% | 1.01 | 2/11 | 0.085 | 0.078 | -0.001 | 0.162 | 0.02 |
| volume_profile | bounce_s2 | 718 | -317.1 | -0.442 | -0.279 | 24.7% | 0.52 | 0/11 | 0.163 | 0.115 | -0.001 | 0.277 | -8.18 |
| volume_profile | core | 371 | -109.3 | -0.295 | -0.228 | 25.9% | 0.65 | 2/11 | 0.070 | 0.075 | -0.003 | 0.141 | -3.78 |
| anchored_vwap | bounce_s2 | 738 | -305.5 | -0.414 | -0.250 | 25.5% | 0.55 | 0/11 | 0.165 | 0.115 | -0.001 | 0.279 | -7.65 |
| anchored_vwap | core | 373 | -82.1 | -0.220 | -0.151 | 27.1% | 0.73 | 3/11 | 0.072 | 0.074 | -0.002 | 0.144 | -2.72 |
| session_high_low | bounce_s2 | 525 | -223.2 | -0.425 | -0.261 | 25.3% | 0.54 | 0/11 | 0.165 | 0.114 | -0.002 | 0.278 | -6.68 |
| session_high_low | core | 281 | -70.9 | -0.252 | -0.183 | 26.0% | 0.70 | 3/11 | 0.072 | 0.076 | -0.003 | 0.145 | -2.66 |

## Conclusion

- None of the optional families improves net expectancy. Round numbers cut the trade count sharply (many levels are added and the strength-based target selection changes) and leave a near-zero result on a tiny sample; volume profile, anchored VWAP and session highs/lows make expectancy worse or no better.
- Base swing + previous day/week/month levels were kept; optional families remain disabled by default.
