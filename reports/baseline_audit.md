# Step 0 — Baseline reproduction and integrity audit

Strategy `15_min_trade`, SPOT/BTCUSDT 15m, 70,080 bars.
All numbers below are walk-forward out-of-sample with fees and slippage applied.

## 1. Baseline reproduced exactly

```
python -m bot.cli validate --symbol BTCUSDT --market SPOT --timeframe 15m \
  --strategy 15_min_trade --train-bars 17280 --test-bars 5760 --step-bars 5760 \
  --no-robustness --reports-dir reports/baseline
```

| Metric | Value |
|---|---|
| OOS trades | 221 |
| Win rate | 22.2% |
| Expectancy | -0.3878R |
| Net | -85.71R |
| Profit factor | 0.375 |
| Avg win / loss | +1.049R / -0.797R |
| Folds | 9 (1 positive) |
| Trials | 81 |

Full record: `reports/baseline.json`.

> Note: the default `validate` windows (train 1000 / test 250) produce **zero**
> OOS trades for this strategy. The published result uses train 17,280 /
> test 5,760 / step 5,760. That is the only window set that reproduces 221 trades.

## 2. Look-ahead audit — PASS, with one finding to fix

| Check | Result |
|---|---|
| Indicators causal (EMA, ATR, BX Trender) | **PASS** — all use trailing windows only; no negative `shift` or forward `rolling` |
| Swing high/low uses only prior bars | **PASS** — `fifteen_min._stop_multiple` slices `low[start:index]`, exclusive of the signal bar |
| Signal fills on next bar's open | **PASS** — engine reads `desired[j-1]` and fills at `opens[j]` |
| Stop overrides applied causally | **PASS** — override indexed at `j-1` |
| Trailing stop cannot react to current bar | **PASS** — `best_extreme` is folded in at step (6), after all intrabar decisions |
| No trade exits in the future | **PASS** — engine asserts `exit_ts <= now_ms` when provided |

**Finding:** 8 of 334 in-sample trades have `bars_held == 0`, i.e. they enter and
are stopped out **on the same bar**. This is not look-ahead — the engine
legitimately checks the entry bar's own range — but it means the entry price is
an open and the stop can be hit within that same bar, so the trade is exposed
to a full bar of adverse range at a stop computed from the *previous* bar's
close. These 8 trades average -1.65R. It is realistic, but the stop distance was
chosen using a close that is not the fill price. Documented, not changed (changing
it would break baseline reproducibility).

## 3. Cost model audit — one important correction

Fee rate 6 bps taker per leg, slippage 5 bps per leg, applied symmetrically to
entry and exit. Funding is 0 (see §4).

**`gross_r` already includes slippage.** Entry and exit prices are slipped
before `gross_r` is computed, so:

```
r_multiple = gross_r - fees_r - funding_r          (verified to 4.4e-16)
slippage_r is NOT subtracted again
```

Therefore "gross edge before any cost" must be computed as `gross_r + slippage_r`:

| Component | R |
|---|---|
| `gross_r` as recorded | -34.43 |
| `gross_r + slippage_r` (**true gross**) | **+8.31** |
| Fees | -51.28 |
| Slippage | -42.73 |
| **Net** | **-85.71** |

This reconciles the brief's "+8R gross edge": it is correct, but only once the
slippage already embedded in `gross_r` is added back. Any downstream analysis
that subtracts `slippage_r` from `gross_r` double-counts it.

## 4. Spot/short mismatch — REAL, and it cannot be fixed by modelling funding

- 110 of 221 trades are SHORT on a series labelled SPOT.
- `funding_r == 0` on every trade, for two independent reasons:
  1. The strategy runs with `perp=False` for SPOT, so `funding_series` is never applied.
  2. **Neither the SPOT nor the USDT-FUTURES parquet has a `funding_rate`
     column.** `bot.backtest.data.load_frame`'s docstring claims funding is
     "joined for perpetuals", but the function only reads the OHLCV parquet and
     performs no join. `bot.data.client.funding_rate_history` exists but is not
     wired into the backtest loader.

**Consequence:** shorting spot is not physically available, and perp shorts are
currently costed with zero funding. Both understate cost. The honest options are
(a) go long-only on SPOT, or (b) move shorts to USDT-FUTURES *and* wire real
funding. Option (b) needs a funding data download, which fetches from the
exchange and writes to disk — outside what I will do unprompted. **Step 1
therefore makes long-only vs long+short an explicit, configurable choice and
reports both**, rather than silently leaving zero-funding shorts in the result.

## 5. What the brief assumes is missing but already exists

Read before implementing, to avoid duplicating working code:

| Brief asks for | Status |
|---|---|
| Cost gate before entry | **Exists** as `RiskParams.min_risk_cost_multiple`; it is a *multiple*, not a `max_cost_r` percentage cap. A proper `max_cost_r` is still needed. |
| Minimum stop distance floor | **Missing** — needs adding. |
| `cooldown_bars` | **Exists** (`RiskParams.cooldown_bars`, default 0). Only the ablation is needed. |
| ATR trailing stop | **Exists** (`trail_atr`, `breakeven_atr`), causal. Only the comparison is needed. |
| `min_hold_bars` | **Missing** — needs adding. |
| Maker/taker configurability | **Exists** (`Costs.maker_fee_bps`, `use_maker_fee`). No limit-order entry model, though. |
| Volatility-scaled slippage | **Missing** — flat `slippage_bps` only. |
| `regime` column | **Written but always empty** (`trades["regime"] = ""` in `walkforward.py`). Needs a real filter. |
| Per-fold parameter re-selection | **Exists and is the core problem** — `walk_forward` re-optimises on every fold. Step 7 must add a fixed-parameter mode. |

## 6. Other confirmed baseline facts

- Stop distance as % of price: min 0.119%, median 0.691%, max 4.36%.
- 71 trades have stops under 0.44% of price.
- Cost in R by stop-distance bucket (confirms the brief's central claim):

| Stop distance | Trades | Avg cost (R) | Avg net R | Win % |
|---|---|---|---|---|
| 0–0.2% | 13 | 1.393 | **-1.306** | 7.7 |
| 0.2–0.44% | 58 | 0.700 | **-0.723** | 13.8 |
| 0.44–0.8% | 124 | 0.378 | -0.271 | 23.4 |
| 0.8–2.0% | 124 | 0.197 | -0.233 | 24.2 |
| 2.0%+ | 15 | 0.084 | +0.014 | 26.7 |

Tight stops are not merely unprofitable, they are *structurally* unprofitable:
the cost alone exceeds 1R.


## 7. Per-trade cost breakdown (baseline 221 trades)

Full per-trade table: `reports/baseline_cost_breakdown.csv`.

| Component | Mean R/trade | Median R/trade | Total R |
|---|---:|---:|---:|
| Fees (`fees_r`) | 0.232 | - | 51.28 |
| Slippage (`slippage_r`) | 0.193 | - | 42.73 |
| Funding (`funding_r`) | 0.000 | - | 0.00 |
| **Total cost** | **0.425** | **0.341** | **94.01** |

`r_multiple = gross_r - fees_r - funding_r` holds to 4.4e-16; `gross_r` already
contains slippage, so `slippage_r` is not subtracted a second time.
