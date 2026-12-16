# Data quality (BTCUSDT USDT-M perpetual, Bitget)

Source: Bitget `/api/v3/market/history-candles` (USDT-FUTURES, BTCUSDT) backfilled to 2020-01-01; all timestamps UTC; one row per closed bar; volume in base coin. Validation checks gaps, duplicate timestamps, missing bars, zero-volume bars, non-positive/inverted prices and return outliers beyond 12 sigma.

| timeframe | rows | first (UTC) | last (UTC) | gaps | missing bars | dupes | zero vol | bad prices |
|---|---:|---|---|---:|---:|---:|---:|---:|
| 15m | 243975 | 2020-01-01 00:00:00+00:00 | 2026-12-16 09:30:00+00:00 | 0 | 0 | 0 | 205 | 0 |
| 1H | 65183 | 2019-07-10 11:00:00+00:00 | 2026-12-16 09:00:00+00:00 | 0 | 0 | 0 | 200 | 0 |
| 4H | 16296 | 2019-07-10 08:00:00+00:00 | 2026-12-16 04:00:00+00:00 | 0 | 0 | 0 | 0 | 0 |
| 1D | 2716 | 2019-07-09 16:00:00+00:00 | 2026-12-14 16:00:00+00:00 | 0 | 0 | 0 | 0 | 0 |

## Findings

- **15m**: 452 return outliers beyond 12 sigma
- **1H**: 126 return outliers beyond 12 sigma
- **4H**: 16 return outliers beyond 12 sigma
- **1D**: clean (UTC timestamps, no gaps/duplicates/inverted bars).
- 15m zero-volume bars: 205 bars between 2020-10-31 16:00:00+00:00 and 2021-06-01 10:45:00+00:00 (early low-liquidity history); prices are intact, bars retained.
- Return outliers beyond 12 sigma are real crash/rally candles, not data errors (largest 15m returns: 2020-03-13 02:30 (+22.2%), 2020-03-12 10:30 (-12.8%), 2023-08-17 21:30 (-12.0%)). They were kept; the conservative stop-first rule and slippage model handle gap moves.

## Funding

- 8h settlements: 7625 rows, 2020-01-01 00:00:00+00:00 to 2026-12-16 08:00:00+00:00; mean rate 0.000105, min -0.003000, max 0.003000, positive share 86.0%.
- Bitget's public endpoint only retains ~100 recent settlements (100 rows). The long-history Binance USDT-M BTCUSDT funding series is used as a proxy; over 100 overlapping settlements the correlation is 0.509 and the mean absolute rate difference is 0.000034 (0.34 bps). Positive rate = longs pay shorts.

Funding is attached to the 15m bar that closes at each settlement timestamp and charged/credited per 8h settlement in R; it is small on average (~0.000R/trade) but is included in every reported result.
