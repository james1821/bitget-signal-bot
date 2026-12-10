# Changelog

Notable changes, grouped by phase. This project is research tooling: nothing here
constitutes a guarantee, and no version places orders.

## Profitability improvements (Phases A–E)

A measured pass over the research pipeline: baseline walk-forward on every
downloaded series, then engine, strategy, gate and search improvements. Nothing
here is claimed profitable; the gate still decides, and on current data it still
refuses everything (see below).

- **Engine exit rules** (`RiskParams`): Chandelier trailing stop, breakeven
  move, re-entry cooldown and a minimum-edge cost filter, all causal by
  construction (levels derived from bars strictly before the bar under test)
  and pinned by prefix-recompute tests. Per-bar stop/target overrides in
  `Signals` are now actually applied, read from the signal bar.
- **Degenerate-ATR guard**: flat early-series bars decay ATR to float noise,
  which divided any move into absurd R-multiples (-39,729R worst trade).
  Entries with signal-bar ATR below 1e-4 of price are refused.
- **`regime_trend`** strategy: EMA-cross direction gated on detected bull/bear
  regimes, flat in sideways (including warm-up).
- **Gate win-rate criterion** is now breakeven-relative by default: the Wilson
  lower bound must beat the breakeven win rate implied by the strategy's own
  realised avg win/loss (a 2R trend system breaks even at ~33% wins, so the
  old flat 0.70 test could never pass one) by a configurable margin, plus a
  weak absolute floor. `win_rate_mode: absolute` restores the historic test.
  Expectancy, PF-lower-bound and DSR criteria are unchanged.
- **Search outcome (2026-12)**: nothing passes the gate. Closest are
  `momentum_vol` + trailing exits on BTC 1D (OOS +0.21R, PF-lower 1.23 vs 1.30
  required, DSR 0.31 vs 0.95) and the `trend_and_reversion` combination
  (+0.22R). BTC 4H remains cost-dominated (~0 expectancy for every family);
  reversion families lose consistently. The binding constraints are
  `profit_factor_lower` and `deflated_sharpe` -- statistical confidence after
  correcting for the configurations searched -- not the win-rate test.

## Phase 7 — Order execution (opt-in, OFF by default)

Execution is **disabled by default** (`mode: off`). Nothing is sent until trading
is explicitly enabled, and LIVE additionally requires `bot trade --live`.

- Signed Bitget client implementing the documented scheme exactly:
  `base64(hmac_sha256(secret, timestamp + METHOD + path + "?" + queryString + body))`.
  The signature is built from the exact query string sent, because re-encoding can
  reorder parameters and produce a rejection that looks like a credentials problem.
- Demo trading uses Bitget's separate Demo API key plus the `paptrading: 1` header.
- Server clock sync on first use, since Bitget rejects a >30s drift.

Safety chain, evaluated in this order before any order: kill switch → mode →
credentials → signal staleness → sizing → risk limits → broker.

- **Two-key LIVE**: `mode: live` in config is not enough; `--live` is also required,
  so one misconfigured YAML file cannot spend real money.
- **Withdrawal scope is refused.** A key that can withdraw is rejected outright;
  this bot never withdraws, so the permission is pure downside.
- **Notional cap is hard.** Position size is derived from the stop distance
  (fixed-fractional risk, matching the backtest's R), then clamped by
  `max_notional_usdt`. A breach raises rather than silently clamping, because a
  silently-clamped order is not the position the strategy believes it holds.
- **Daily loss halt, order cap, position cap**, all enforced in code.
- **Kill switch** is a file (`data/KILL_SWITCH`) so it can be tripped from a shell
  without a Python console: `bot kill` / `bot kill --release`.
- **Stale-signal guard** refuses to act on an entry older than the configured window.

Paper mode never touches the network and is documented as verifying plumbing, not
estimating slippage: cost realism lives in the backtester.

40 tests cover this layer, including signature correctness against an
independently computed HMAC, the 401-is-not-retried rule, and every guard failing
closed.

## Account connection check

- `bot connect --demo|--live` verifies credentials with **read-only** calls only:
  it reads balances and never places, amends or cancels anything. Connecting an
  account must not be able to change it.
- A balance read is sufficient proof of the signature, since any one of key,
  secret or passphrase being wrong returns 401.
- Reports clock drift, because Bitget rejects requests more than 30s out of sync,
  and that failure otherwise looks like a credentials problem.
- Non-numeric or zero balances are skipped rather than crashing the summary.

## Phase 6 — Paper tracking and hardening

- Paper-trade tracking resolves every alert to target / stop / timeout using later
  candles, with the same pessimistic intrabar rules as the backtester (stop wins
  when a bar contains both levels; gaps fill at the open, so losses can exceed 1R).
- Weekly live-vs-backtest report. A strategy is flagged `drift` only when its live
  win rate falls below its own backtest lower bound *and* at least 20 trades have
  closed; anything smaller is `insufficient` and is never auto-disabled.
- `bot serve` schedules scans just after each candle close (APScheduler, coalescing
  and a misfire grace window so a sleeping laptop runs once on wake rather than
  replaying every missed job) plus 6-hourly maintenance.
- Docker image runs as a non-root user and needs no trading credentials.

## Phase 5 — Live scanner and alerts

- Scanner evaluates only registry-approved strategies; it cannot trade.
- `replay()` and `scan_once()` share one decision function, so a dry run cannot
  disagree with a live run.
- Dedupe is a UNIQUE index on `(strategy, signal bar, side)`; cooldown is separate
  and blocks rapid re-entries after a whipsaw.
- Signals are logged before delivery, so a Telegram outage loses nothing.
- Alerts carry symbol, side, timeframe, entry/stop/target, strategy, OOS win rate
  with its confidence interval, trade count, expectancy, profit factor, regime and
  an explicit "historical estimate, not a guarantee" line.
- `/status` and `/signals` Telegram commands.

## Phase 4 — Statistical gate

- Ten criteria, all required, judged on confidence bounds rather than point
  estimates.
- Rejects degenerate reward/risk, insufficient regime breadth, a current regime
  where the strategy loses, and a parameter setting that is not a plateau.
- Deflated Sharpe with the true trial count as multiple-testing control.
- SQLite registry: approvals expire, failed decisions are recorded for audit,
  rows are detached snapshots.

## Phase 3 — Validation

- Rolling walk-forward with warm-up bars taken from before each test window so
  indicators are valid on the first test bar; trades clipped to the test period.
- Parameter robustness over one-step neighbours, requiring a real plateau.
- Monte Carlo on fixed-fractional R-multiples (fixes a >100% drawdown artifact).
- Regime splits requiring a meaningful sample before calling a regime positive.
- Wilson interval and Deflated Sharpe, both tested against their defining claims.

## Phase 2 — Strategies and backtester

- Five strategies, each implementing long and short: EMA cross, RSI reversion,
  Donchian breakout, Bollinger (reversion and squeeze), momentum with volatility
  filter.
- Deterministic engine: next-open fills, ATR stops/targets, explicit intrabar
  precedence, time stops, fees, slippage and funding.
- `bot backtest` for in-sample exploration, clearly labelled as not evidence.

## Phase 1 — Data layer

- Bitget v3 public market data only; no trading credentials anywhere.
- Runtime symbol discovery, including tokenised stocks via `isReality`.
- Incremental Parquet sync with coverage and quality reporting.
- Fixed three real data-loss bugs found by testing against live data: one page per
  90-day window, `endTime` being exclusive (177 phantom gaps across 178 pages), and
  the seam between the two candle endpoints dropping exactly one bar.
