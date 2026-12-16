# Design decisions

Every non-obvious choice is recorded here with its evidence, because most of them
were driven by observed API behaviour rather than documentation.

---

## D1. Public v3 API, not the v2 endpoints most tutorials use

**Date:** 2026-12-03
**Decision:** Target `https://api.bitget.com/api/v3/market/...`.

The v2 endpoints still answer, but the current docs and the live instrument
metadata (`isReality`, `instrumentType`, `marketRegion`, `isin`) are on v3.
`isReality` in particular is the only reliable way to identify tokenised stocks,
and it does not exist on v2.

## D2. Store epoch milliseconds, not datetimes

**Date:** 2026-12-03
**Decision:** Bar timestamps (`ts`) are stored as `int64` epoch milliseconds.

Bitget's `1D` bars are aligned to **UTC+8 midnight**, not UTC midnight. Verified:
`1795881600000` is `2026-11-28 16:00 UTC` = `2026-11-29 00:00 UTC+8`. Converting
to naive datetimes would silently shift every daily bar and corrupt any later
time-based join or resample. Raw milliseconds keep the exchange's own alignment.

## D3. Tokenised stocks are discovered, never assumed

**Date:** 2026-12-03
**Decision:** Classify from instrument metadata at runtime; no hardcoded symbol list.

Live counts on 2026-12-03 from `GET /api/v3/market/instruments?category=SPOT`:
2672 `stock`, 306 `etf`, 564 `crypto` (plus 113 `crypto` pairs flagged
`isReality=yes` and 2 `metal`). The tradable set changes without notice, so the
list is rebuilt on every discovery run and written to `data/instruments.json`.

**Ordering matters:** every `instrumentType == "etf"` pair is *also*
`isReality == yes`. Checking reality first would report all 306 ETFs as stocks,
so the `etf` check must come first.

## D4. `history-candles` is the only trustworthy backfill endpoint

**Date:** 2026-12-03
**Decision:** All backfill goes through `history-candles`; `candles` is used only
for a recent top-up.

Measured behaviour:

| Endpoint | Page size | Span cap | Serves old data? |
| --- | --- | --- | --- |
| `/api/v3/market/candles` | 1000 | 90 days | **No** — rolling ~90-day window |
| `/api/v3/market/history-candles` | 100 | 90 days | Yes, any age |

Proof: a 7-day 4H request for 2024 or 2025 returns `code=00000` with an **empty
list** from `candles`, while `history-candles` returns all 42 bars. Using
`candles` for the older part of a backfill silently returns nothing.

## D5. Backwards paging, and `endTime` is exclusive

**Date:** 2026-12-03
**Decision:** Walk backwards, resuming at the oldest received timestamp.

`history-candles` returns the **newest** rows inside a window. With a 100-row page
against a 90-day 4H window (540 bars), resuming naively loses data.

The subtle bug: **`endTime` is exclusive.** Requesting `end=04:00` returned rows
strictly before `04:00`. An early version resumed at `oldest - interval`, which
skipped exactly one bar per page — observed as **177 gaps across 178 pages**,
distributed evenly at ~22 per year. Resuming at `oldest` itself fixed it: gap
count went 177 → 0.

A regression test (`test_page_boundaries_do_not_lose_a_bar`) fails with the bug
reintroduced (6511 vs 6570 bars) and passes when fixed.

## D6. Forming candles are dropped, always

**Date:** 2026-12-03
**Decision:** `completed_bars()` removes any bar whose close time is not yet past.

The newest returned candle is usually incomplete. Storing it would leak a
partially-known price into the backtest. This is enforced at write time in the
data layer, not in the backtester, so no downstream code can bypass it.

## D7. Instrument `launchTime` sentinels mean "unknown"

**Date:** 2026-12-03
**Decision:** Treat `""`, `"0"` and `"-1"` as missing, and probe for real depth.

Futures instruments commonly report `launchTime = "0"`. An early version
substituted "one year ago", which truncated history and made USDT-FUTURES
BTCUSDT look like it had 364 daily bars when it actually has 2703 (back to
2019-07). When there is no listing date we now walk until the API returns an
empty page and report where data truly begins.

## D8. Truncation is loud, never silent

**Date:** 2026-12-03
**Decision:** `SyncResult.truncated` is set when the page budget runs out, and
the CLI prints `partial` with instructions.

`history-candles` pages are only 100 rows, so a page budget that is too small
silently produces incomplete history — the worst failure mode for this project.
`data.max_pages` defaults to 400 (8 years of 4H is ~176 pages) and exhaustion is
reported explicitly.

## D9. Session-based instruments are not "gappy"

**Date:** 2026-12-03
**Decision:** Gap counts are still reported, but not raised as problems for
`isReality` / ETF instruments.

Tokenised stocks only trade during exchange sessions, so overnight and weekend
holes are market structure. RCVCOUSDT shows 31 "gaps" in 4H that are simply the
US trading calendar. Marking them as data loss would train us to ignore a real
warning.

## D10. Test doubles must mirror the API's awkward edges

**Date:** 2026-12-03
**Decision:** The fake client models the *exclusive* `endTime` and the
rolling `candles` window.

An earlier fake used an inclusive bound, so the boundary test passed while real
data still lost a bar per page. A test double that is kinder than production
hides exactly the bugs worth catching.

## D11. `int` coercion failures must not be silent

**Date:** 2026-12-03
**Decision:** `Interval` labels are canonicalised at the client boundary.

Bitget is case-sensitive: `4h` returns HTTP 400 `Parameter 4h error`, `4H` works.
Minute labels are lowercase and hour/day labels uppercase, so a blanket
`.upper()` would break `15m`. `canonical_interval()` matches case-insensitively
against the documented set and returns the canonical label.

## D12. A 4xx is never retried

**Date:** 2026-12-03
**Decision:** Retry only transport errors and 408/425/429/5xx.

Bitget reports validation failures as HTTP 400 with a JSON body
(`{"code":"40020","msg":"Parameter 4h error"}`). The original client retried
every 4xx five times, burning ~8 seconds and surfacing a useless
"failed after 5 attempts" instead of the actual cause. The body is now parsed
and raised as `BitgetAPIError(code, msg)`.

---

## Known constraints carried into later phases

- **Funding history is only 90 days** on `history-fund-rate`. Perpetual cost
  modelling for multi-year backtests cannot be fully reconstructed from the API.
  This must be disclosed wherever funding-adjusted results are reported.
- **Tokenised-stock histories are very short.** RCVCOUSDT launched 2026-10-20:
  37 daily bars. The gate's 100-trade minimum is unreachable for such symbols, so
  they will be rejected as low-confidence rather than quietly loosened.
- **Early 2018 spot data is sparse** (e.g. 14 bars returned for a 43-bar window).
  This appears to be genuine exchange-side sparsity, not a fetch bug, and the
  data-quality report surfaces it.

---

## D13. Hand-written backtest engine instead of vectorbt or backtesting.py

**Date:** 2026-12-03
**Decision:** Implement a deterministic single-position engine rather than adopt a
library.

Three reasons, in order of importance:

1. **Funding.** Perpetual backtests must accrue funding per settlement. Neither
   library does this, and bolting it on afterwards is more work than the engine.
2. **Intrabar precedence.** Whether a bar containing both the stop and the target
   is a win or a loss decides whether an equity curve is plausible or fantasy.
   Here it is an explicit, configurable, tested rule (`stop_first` by default).
3. **Structural no-look-ahead.** A signal from bar *t* can only ever fill at bar
   *t+1*'s open, so even a buggy strategy cannot trade on itself.

vectorbt also pulls ~40 transitive dependencies including numba; that is a large
supply-chain surface for something the project needs to audit.

## D14. Fixed-fractional R sizing for Monte Carlo and OOS equity

**Date:** 2026-12-03
**Decision:** Compound R-multiples at a configurable `risk_per_trade` (default 1%).

This fixed a real reporting bug. The first implementation compounded raw price
returns, which implicitly assumes the entire account is committed to every trade.
It reported **101.7% drawdown and a 100% ruin probability** for a strategy whose
actual path drawdown was ~6%. That is not a market fact, it is a sizing artifact,
and shipping it would have made the gate's drawdown criterion meaningless.

Fixed-fractional risk is also how a signal service would realistically be
followed, and it makes drawdown directly comparable to a percent-based limit.

## D15. Win rate and profit factor are judged on confidence bounds

**Date:** 2026-12-03
**Decision:** Wilson lower bound for win rate; bootstrap lower bound for PF.

The gate's headline case is deliberately unflattering: a strategy winning **70 of
100 trades** has a Wilson 95% interval of **60.4%-78.1%**, so it is *refused* by a
0.70 lower-bound requirement. That is the whole point. Quoting "70% win rate"
would be true and misleading; the honest statement is "somewhere around 60-78%".

Wilson is used rather than the normal approximation because it cannot produce a
negative lower bound at the sample sizes this gate operates at.

## D16. Deflated Sharpe takes per-trade Sharpe, not annualised

**Date:** 2026-12-03
**Decision:** DSR consumes the Sharpe of the trade sequence at trade frequency.

Getting this wrong inverts the correction. An annualised Sharpe of 1.5 over 500
observations deflates to a probability of 1.0 for *any* number of trials, silently
disabling the multiple-testing control entirely — which is what the first
implementation did. A per-trade Sharpe of 0.15 over 500 trades is already strong,
and it correctly deflates as trials increase (verified by test).

The true number of trials is recorded per fold. Under-reporting it is the easiest
way to manufacture a fake edge.

## D17. Train selection and OOS significance are different thresholds

**Date:** 2026-12-03
**Decision:** `min_train_trades` (10) is separate from `min_os_trades` (100).

Found by running it: reusing the OOS threshold for train selection meant a single
strategy could not select anything inside a 1000-bar training window, so the run
produced **zero** out-of-sample trades and reported a meaningless all-zero row.
Selection only needs enough trades to compare configurations; significance is a
property of the concatenated OOS record.

## D18. Robustness requires enough neighbours to judge

**Date:** 2026-12-03
**Decision:** A plateau needs >= 4 neighbours, a majority profitable, and a
profitable median.

A configuration at the *edge* of its grid has almost no neighbours. The first
version reported "1/1 neighbours profitable, PASS" for a `slow=89` setting that
sat at the grid maximum. That is unverified, not robust, and is now reported as a
failure with an explicit note.

## D19. Composite signals are causal by construction; tests enforce it

**Date:** 2026-12-03
**Decision:** Every indicator and strategy has a "truncated recompute" test.

Each one is recomputed on a prefix of the data and must produce identical values
for the overlapping bars. Donchian channels are additionally shifted by one bar so
bar *t* is never tested against a channel containing its own high — the classic
breakout backtest bug that manufactures entries which could not have existed.

## D20. Registry rows are detached snapshots, not ORM objects

**Date:** 2026-12-03
**Decision:** Queries return plain `StrategySnapshot` / `SignalSnapshot` records.

Returning live ORM instances produced real `DetachedInstanceError` crashes as soon
as the session closed. A related slip — `is_live` as a method on one class and a
property on another — made `if row.is_live` always truthy, which would have
silently made failed strategies look live. Both are now snapshots with `is_live`
as a property.

## D21. Dedupe is a database constraint, not application logic

**Date:** 2026-12-03
**Decision:** `signals.dedupe_key` is UNIQUE; insert returns None on conflict.

Application-level "have I seen this?" checks race. A unique index is correct even
with two scanner processes, and the key includes the strategy fingerprint *and*
the signal bar, so the same setup on a later bar can alert again while a repeated
detection of the same bar cannot.

Cooldown is deliberately separate: dedupe blocks one bar, cooldown blocks a rapid
series of re-entries after a whipsaw.

## D22. Alerts are logged before delivery is attempted

**Date:** 2026-12-03
**Decision:** Persist the signal row first, then send.

A Telegram outage must not lose an alert. Logging first means the failure is
visible and recoverable rather than invisible. A missing Telegram configuration in
live mode is recorded as a failed delivery, not silently skipped.

## D23. Drift auto-disable requires evidence, and only on `drift`

**Date:** 2026-12-03
**Decision:** Disable only when live win rate falls below the backtest's own lower
bound *and* at least 20 trades have closed.

A 3-trade losing streak is not evidence of decay. Those rows are reported as
`insufficient` and explicitly excluded from auto-disable, because disabling on
small samples would churn the registry without evidence while feeling diligent.

## D24. Dry-run replay shares the live code path

**Date:** 2026-12-03
**Decision:** `replay()` and `scan_once()` both call `evaluate_strategy()`.

The spec asks that a dry run "produce the same alerts a live run would". That is
only testable if there is one implementation; two code paths that are meant to
agree always diverge eventually. The replay test asserts the replayed set is a
subset of raw detections (subset because replay additionally applies cooldown).


## D25. Finer timeframes exposed a silent backfill hole

**Date:** 2026-12-04
**Decision:** Backfill one way only — paged backwards from `now`, for the whole range.

Syncing 15m BTC produced a **79.6-day hole** (7,637 bars) that no daily series ever
showed. Two separate causes, both only visible on fine timeframes:

1. The recent tail was fetched with the `candles` endpoint, capped at 1000 rows.
   On daily bars that is ~2.7 years, so nothing looked wrong. On 15m it is ~10
   days, leaving everything between the backward walk's 90-day cutoff and today
   unfetched.
2. A forward-walk fix (paging `history-candles` in 90-day windows) was also wrong:
   that endpoint returns the **newest** rows in a window, so a window holding 540
   bars yields only its last 100 and a forward cursor steps past the rest. Caught
   by the existing `test_deep_4h_backfill_collects_every_bar_not_just_one_page`
   test, which failed with 100 of 540 bars.

Backward paging handles both, because the next window always continues from the
oldest row actually received. The regression tests that caught this were written
for exactly this class of bug and are why it was found in minutes rather than
after a corrupted backtest.

Also adds `--max-pages`, since 15m needs ~700 pages and the default budget of 400
would have truncated history silently.

## D26. 15m is not viable at retail costs (measured, not assumed)

**Date:** 2026-12-04
**Finding:** No strategy in this project is profitable on 15m BTC, at any cost level
above zero, on 2 years of data.

Measured on 70,080 real 15m bars:

| Cost level | Profitable configs | Best expectancy |
| --- | --- | --- |
| Zero cost (diagnostic) | **30 of 78** | +0.0471R |
| Fee only (12bp round trip) | **0 of 78** | -0.1805R |
| Real (22bp round trip) | **0 of 78** | -0.3113R |

A round trip costs **22bp**, which is ~48% of a 2-ATR stop and roughly one full
median 15m bar range (22.8bp). The raw signal is real but tiny (+0.047R), and fees
alone eliminate it before slippage is considered.

Attempts to rescue it, all negative:

- Wider targets / longer holds (2/4 → 5/15 ATR, hold 96 → 576 bars): expectancy
  improved monotonically from -0.46R to -0.14R but never crossed zero. Fewer trades
  reduce cost drag; they do not create an edge.
- USDT-FUTURES instead of SPOT: -0.3055R, essentially identical (funding adds a
  little more drag).

Walk-forward gate result on the best candidate: **expectancy -0.337R, profit factor
0.15, max drawdown 43.4%, Deflated Sharpe 0.0000, 0 of 3 regimes positive.**

**Conclusion:** 15m needs either substantially lower fees (maker rebates, higher
tier, or a fee-discount arrangement) or a signal far stronger than anything in this
family. Raising position size or loosening the gate does not change this: the
expectancy is negative per trade, so trading more or bigger only loses faster.

## D27. Trade charts read recorded levels, never recomputed ones

**Date:** 2026-12-15
**Decision:** The engine persists diagnostic-only fields (`stop_path`,
`target_path`, `exit_gap`, `both_levels_touched`, `fees_r`, `funding_r`,
`slippage_r`) on each trade row; the viewer renders those exact values against
the exact OHLCV frame the backtest saw.

Recomputing stops or targets in the chart code would drift from what the engine
actually executed (slippage, intrabar stop-first, gap fills, causal trailing),
so the chart would quietly disagree with the metrics it is meant to explain.
Execution decisions and all legacy trade columns are unchanged; the new fields
are written when a trade closes and never feed back into the engine. The tester
keeps the exact `BacktestReport`, frame and trade rows in a bounded in-memory
cache keyed by `run_id`, so a chart request cannot race a newer run or read a
different slice of data. Validation reports store R-multiples without account
equity, so report-sourced charts display normalized 1R sizing and say so.

## D28. 15 Min Trade: approximation labelled, no fixed TP, gate unchanged

**Date:** 2026-12-15
**Decision:** Implement the requested 15-minute strategy as `15_min_trade`
(display alias `15 Min Trade`) using the existing registry, engine, walk-forward
pipeline and dashboard. The BX Trender component is kept in its own module and
labelled **`BX Trender Approximation`** everywhere because the original
Puppytherapy Pine source could not be verified line-for-line; the reconstruction
follows the public QuantTherapy B-Xtrender Backtest Edition / TDX formula and
does not claim to reproduce TradingView bar-for-bar.

The original strategy has no fixed take-profit. Rather than silently adding a
target, `RiskParams.take_profit_atr=0` now means "no fixed target" (target price
is NaN and no target path exists), and opposing signals become flat signals that
the engine fills at the next bar's open with reason `signal`. Emergency stop
(prior-swing ATR override from the signal bar), maximum holding period and the
optional UTC-day realized-R loss breaker (`max_daily_loss_r`, default 0 for all
existing strategies, 3R for this strategy) are separate risk controls and are
labelled as such in trade details. The gate, its thresholds and live-execution
safeguards were not changed.

**Measured outcome (real 15m data, realistic costs):** the strategy fails the
statistical gate on BTCUSDT SPOT (221 OOS trades, -0.3878R expectancy, PF 0.37,
DSR 0.000, 0/3 positive regimes, 0/3 neighbours profitable), on ETHUSDT SPOT
(232 trades, -0.2396R, PF 0.51, DSR 0.000) and on USDT-FUTURES BTCUSDT
(215 trades, -0.3815R, PF 0.37; funding unavailable in local data so funding is
zero). All four six-month periods were negative on BTC and ETH. At 0.5%/1%/2%
risk the BTC SPOT max drawdowns were 35.3%/58.4%/83.1%, so 2% is not
sustainable. The official gate verdict is `LOW_CONFIDENCE` only because the
729.99-day history is 15 minutes below the 730-day threshold; every statistical
criterion fails. The strategy is marked **FAILED**, and no parameter or gate
change was made to rescue it.
