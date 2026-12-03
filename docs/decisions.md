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
