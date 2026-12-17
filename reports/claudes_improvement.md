# Claudes_SupandRes improvement — dev walk-forward

Fixed-parameter rolling walk-forward on dev only; train 365d, test 180d, step 180d, warmup 4000 bars. Costs: maker 2 bps / taker 6 bps, 0.05 ATR slippage, 1 bp/8h funding proxy. Holdout untouched.

| variant | trades | net R | avg R | win % | PF | max DD R | folds + | avg cost R | t-stat | top5-removed avg R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 139 | -42.66 | -0.307 | 24.5 | 0.45 | 43.18 | 1/11 | 0.069 | -3.87 | -0.406 |
| strength6 | 98 | -20.05 | -0.205 | 27.6 | 0.57 | 22.94 | 2/11 | 0.064 | -2.18 | -0.335 |
| rr_band | 79 | -13.62 | -0.172 | 29.1 | 0.66 | 15.81 | 4/11 | 0.067 | -1.51 | -0.334 |
| strength6_rr | 52 | -4.31 | -0.083 | 32.7 | 0.81 | 6.34 | 3/11 | 0.061 | -0.62 | -0.303 |
| strength6_rr_cap17 | 31 | -5.29 | -0.171 | 32.3 | 0.68 | 7.01 | 3/11 | 0.068 | -0.93 | -0.515 |
| fixed_target | 138 | -60.42 | -0.438 | 23.9 | 0.41 | 62.84 | 0/11 | 0.103 | -4.59 | -0.572 |
| trail_off | 137 | -45.52 | -0.332 | 23.4 | 0.44 | 46.04 | 2/11 | 0.068 | -4.01 | -0.436 |
| trail_breakeven | 139 | -39.04 | -0.281 | 23.7 | 0.46 | 39.56 | 1/11 | 0.071 | -3.71 | -0.374 |
| trail_breakeven_wider | 139 | -39.75 | -0.286 | 23.0 | 0.45 | 40.27 | 1/11 | 0.071 | -3.78 | -0.380 |
| strength6_rr_fixed | 51 | -18.09 | -0.355 | 23.5 | 0.47 | 18.65 | 2/11 | 0.102 | -2.38 | -0.622 |
| strength6_rr_be | 52 | -2.75 | -0.053 | 32.7 | 0.87 | 6.05 | 3/11 | 0.061 | -0.40 | -0.270 |
| strength6_rr_fixed_be | 51 | -11.73 | -0.230 | 23.5 | 0.58 | 13.69 | 3/11 | 0.102 | -1.57 | -0.483 |
| strength6_rr_fixed_be_wider | 51 | -2.95 | -0.058 | 19.6 | 0.89 | 11.09 | 3/11 | 0.103 | -0.18 | -0.532 |

## Per-fold net R (trades)

| variant | f0 | f1 | f2 | f3 | f4 | f5 | f6 | f7 | f8 | f9 | f10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | -9.3 (37) | -2.6 (16) | -5.2 (12) | -5.9 (17) | -7.1 (10) | -0.7 (6) | 1.2 (10) | -3.4 (10) | -0.9 (6) | -4.1 (8) | -4.6 (7) |
| strength6 | -1.1 (26) | 1.7 (9) | -1.0 (9) | -5.6 (14) | -6.7 (8) | -1.5 (4) | 1.8 (5) | -2.6 (8) | -0.9 (6) | -3.1 (6) | -1.1 (3) |
| rr_band | -3.1 (21) | 0.4 (11) | -5.2 (8) | -2.1 (7) | -2.7 (6) | 0.4 (4) | 2.3 (6) | 0.9 (4) | -0.2 (4) | -2.3 (4) | -2.2 (4) |
| strength6_rr | -2.2 (13) | 2.9 (6) | -1.9 (5) | -0.3 (6) | -2.3 (4) | -0.8 (3) | 0.7 (3) | 0.9 (4) | -0.2 (4) | -0.1 (1) | -1.1 (3) |
| strength6_rr_cap17 | -0.4 (8) | 0.6 (3) | -1.9 (5) | -0.6 (5) | -2.3 (3) | 0.3 (2) | 1.8 (1) | -1.1 (1) | -0.4 (1) | -0.1 (1) | -1.1 (1) |
| fixed_target | -15.4 (37) | -2.4 (15) | -5.1 (12) | -9.7 (17) | -4.3 (10) | -5.0 (6) | -1.3 (10) | -6.3 (10) | -3.4 (6) | -3.4 (8) | -4.1 (7) |
| trail_off | -12.1 (37) | -3.3 (16) | -5.2 (12) | -6.2 (16) | -7.1 (10) | -0.7 (6) | 1.2 (10) | -3.4 (10) | 0.1 (6) | -4.1 (7) | -4.6 (7) |
| trail_breakeven | -7.3 (37) | -1.3 (16) | -5.2 (12) | -7.1 (17) | -7.1 (10) | -0.7 (6) | 1.2 (10) | -3.4 (10) | -0.5 (6) | -4.1 (8) | -3.5 (7) |
| trail_breakeven_wider | -7.6 (37) | -1.3 (16) | -5.2 (12) | -7.1 (17) | -7.1 (10) | -0.7 (6) | 1.2 (10) | -3.4 (10) | -0.6 (6) | -4.4 (8) | -3.5 (7) |
| strength6_rr_fixed | -6.3 (13) | -1.0 (5) | -2.9 (5) | -0.6 (6) | -1.0 (4) | -2.9 (3) | 0.6 (3) | -2.3 (4) | -1.9 (4) | -0.0 (1) | 0.0 (3) |
| strength6_rr_be | -1.9 (13) | 2.9 (6) | -1.9 (5) | -0.0 (6) | -2.3 (4) | -0.8 (3) | 0.7 (3) | 0.9 (4) | -0.2 (4) | -0.1 (1) | -0.1 (3) |
| strength6_rr_fixed_be | -5.0 (13) | 0.1 (5) | -1.9 (5) | -0.3 (6) | -1.0 (4) | -2.4 (3) | 1.2 (3) | -2.2 (4) | -1.7 (4) | -0.0 (1) | 1.4 (3) |
| strength6_rr_fixed_be_wider | -6.2 (13) | -0.4 (5) | 11.2 (5) | -1.3 (6) | -1.3 (4) | -2.4 (3) | 0.6 (3) | -2.4 (4) | -1.9 (4) | -0.1 (1) | 1.1 (3) |

## Exit breakdown

- **baseline**: stop: 54 trades, -59.7R, avg -1.11; target: 73 trades, 20.8R, avg 0.28; trail: 12 trades, -3.7R, avg -0.31
- **strength6**: stop: 30 trades, -33.1R, avg -1.10; target: 58 trades, 15.3R, avg 0.26; trail: 10 trades, -2.3R, avg -0.23
- **rr_band**: stop: 27 trades, -30.0R, avg -1.11; target: 46 trades, 16.9R, avg 0.37; trail: 6 trades, -0.6R, avg -0.09
- **strength6_rr**: stop: 14 trades, -15.4R, avg -1.10; target: 33 trades, 10.9R, avg 0.33; trail: 5 trades, 0.2R, avg 0.05
- **strength6_rr_cap17**: stop: 12 trades, -13.2R, avg -1.10; target: 18 trades, 8.0R, avg 0.44; trail: 1 trades, -0.1R, avg -0.05
- **fixed_target**: stop: 82 trades, -90.4R, avg -1.10; trail: 56 trades, 30.0R, avg 0.54
- **trail_off**: stop: 61 trades, -67.4R, avg -1.10; target: 76 trades, 21.9R, avg 0.29
- **trail_breakeven**: stop: 52 trades, -57.5R, avg -1.10; target: 71 trades, 18.5R, avg 0.26; trail: 16 trades, -0.1R, avg -0.00
- **trail_breakeven_wider**: stop: 52 trades, -57.5R, avg -1.10; target: 71 trades, 18.5R, avg 0.26; trail: 16 trades, -0.8R, avg -0.05
- **strength6_rr_fixed**: stop: 26 trades, -28.4R, avg -1.09; trail: 25 trades, 10.3R, avg 0.41
- **strength6_rr_be**: stop: 13 trades, -14.3R, avg -1.10; target: 33 trades, 10.9R, avg 0.33; trail: 6 trades, 0.7R, avg 0.11
- **strength6_rr_fixed_be**: stop: 24 trades, -26.2R, avg -1.09; trail: 27 trades, 14.5R, avg 0.54
- **strength6_rr_fixed_be_wider**: stop: 24 trades, -26.2R, avg -1.09; trail: 27 trades, 23.2R, avg 0.86

## Holdout (one-time, selected config `strength6_rr_be`)

Config: `min_strength=6.0`, `min_rr=1.75`, `max_rr=3.0`, `trail_breakeven=1`.

- Period: 2026-06-17 to 2026-12-16 (17,473 bars), evaluated once.
- Result: 3 trades, net **+3.86R**, avg **+1.288R**, win 100%, PF inf, max DD 0R, avg cost 0.029R.
- Caveat: 3 trades is statistically meaningless. The filter idea was also motivated from an
  exploratory full-history trade list that included this period, so this is not a clean
  untouched holdout in the strict sense.

## Full-history check (selected config)

- 69 trades, net **-0.06R**, avg **-0.001R**, win 39.1%, PF 1.00, max DD 5.1R, avg cost 0.061R.
- Exits: stop 19 trades (-20.9R), target 42 (+19.9R), trail 8 (+0.9R).

## Verdict

- The strength/RR filters remove most of the losing tail: dev walk-forward improves from
  -42.66R (139 trades) to -2.75R (52 trades, avg -0.053R, PF 0.87, 3/11 folds positive,
  max DD 6.05R, t=-0.40). Still negative on dev and far below 300 trades, so **no validated
  positive edge**.
- Exit logic results: fixed initial target is much worse (-60.4R) — the dynamic re-targeting
  acts as a useful loss-cutting/scratch exit; turning trailing off is slightly worse (-45.5R);
  a breakeven floor after +1R helps (-42.7R -> -39.0R standalone, -4.31R -> -2.75R combined).
- Selected config is now the strategy default. The original `sr_dynamic.py` behaviour can be
  restored with `min_strength=3`, `min_rr=1.5`, `max_rr=0`, `trail_breakeven=0`.
- Next priority: entry confirmation / limit placement to reduce immediate stop-outs, and more
  trades/symbols to get statistical power.
