# S/R engine validation

Development sample: BTCUSDT USDT-M perpetual 15m, 2020-01-01 to 6 months before the end of the downloaded data. The final 6 months are untouched until the final holdout run.

## Method

- Nearest causal support/resistance zones from `build_sr_features` with left/right=5, tolerance=0.75 ATR, HTF swings + previous day/week/month levels enabled.
- First tag of a zone (cooldown 8 bars), approached from the correct side.
- Outcome over the next 16 bars: **reaction** if price moves 0.75 ATR away from the zone edge before a close breaks the zone by 0.25 ATR; **break** if the close breaks first; otherwise neutral. If both happen on the same bar, the break wins (conservative).
- Bucket edges are quartiles of strength on the first 70% of events; the table below is the last 30% out-of-sample.

Events: 18405 total; train strength edges = 1.49, 4.03, 8.96

## Out-of-sample reaction by strength bucket

| bucket | events | reaction % | break % | neutral % | reaction/(reaction+break) % | avg fav (ATR) | avg adv (ATR) | avg strength |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 (weak) | 1495 | 69.6 | 28.2 | 2.1 | 71.2 | 1.15 | 0.49 | 1.16 |
| Q2 | 1473 | 70.5 | 27.5 | 2.0 | 71.9 | 1.04 | 0.52 | 2.59 |
| Q3 | 1325 | 71.3 | 23.0 | 5.7 | 75.6 | 1.02 | 0.72 | 6.12 |
| Q4 (strong) | 1229 | 72.5 | 17.4 | 10.1 | 80.6 | 1.06 | 0.87 | 16.13 |

## In-sample (first 70%) for reference

| bucket | events | reaction % | break % | neutral % | reaction/(reaction+break) % | avg fav (ATR) | avg adv (ATR) | avg strength |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 (weak) | 3269 | 68.3 | 29.5 | 2.1 | 69.8 | 1.10 | 0.49 | 1.21 |
| Q2 | 3173 | 69.7 | 27.4 | 2.8 | 71.8 | 1.07 | 0.58 | 2.55 |
| Q3 | 3220 | 73.7 | 20.9 | 5.4 | 77.9 | 1.07 | 0.74 | 6.17 |
| Q4 (strong) | 3221 | 75.5 | 13.4 | 11.1 | 84.9 | 1.07 | 0.82 | 17.00 |

Spearman correlation (test): strength vs reaction = 0.018; strength vs favourable excursion = -0.050.

## Out-of-sample by level family

| family | events | reaction % | break % | avg fav (ATR) | avg adv (ATR) |
|---|---:|---:|---:|---:|---:|
| 15m | 2914 | 71.3 | 24.2 | 1.04 | 0.70 |
| prev | 1394 | 69.2 | 30.8 | 1.14 | 0.42 |
| 1H | 785 | 71.3 | 21.5 | 1.08 | 0.76 |
| 4H | 286 | 73.8 | 10.5 | 1.05 | 0.71 |
| 1D | 125 | 70.4 | 5.6 | 0.99 | 0.66 |

## Config comparison

| left/right | tol ATR | events | Q1 react % | Q4 react % | Q4-Q1 | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 0.75 | 18405 | 69.6 | 72.5 | +2.9 | 0.018 |
| 3 | 0.75 | 18033 | 69.2 | 72.5 | +3.3 | 0.032 |
| 8 | 0.75 | 17644 | 68.6 | 73.4 | +4.8 | 0.038 |
| 5 | 0.50 | 20363 | 70.6 | 71.1 | +0.5 | 0.013 |
| 5 | 1.00 | 16467 | 70.0 | 74.5 | +4.5 | 0.041 |

## Verdict

Resolved reaction rate (reaction / (reaction + break)): Q1 weak 71.2% vs Q4 strong 80.6% (+9.5 pp; informative (stronger zones break less often)). The raw reaction rate (including neutral tags that hover) is nearly flat, and the average favourable excursion is ~1.0 ATR in every bucket, so strength mostly predicts *not breaking* rather than a bigger bounce. Strength modes `max`, `recency`, `sqrt_sum` and `mean` were also tried on development and did not produce a positive strength-vs-reaction-magnitude relationship; the sum-of-touches score was kept.
