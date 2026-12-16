# Changelog

Notable changes, grouped by phase. This project is research tooling: nothing here
constitutes a guarantee, and no version places orders.

## 15 Min Trade strategy (research result: FAILED gate)

A 15-minute EMA-cloud pullback strategy with BX Trender confirmation, integrated
into the existing registry, engine, tester, walk-forward pipeline and dashboard.

- **Strategy** (`bot.strategies.fifteen_min.FifteenMinTrade`, registry name
  `15_min_trade`, display alias `15 Min Trade`): LONG requires EMA 21 > 89 > 200,
  a pullback touching EMA 89 within a configurable window, BX Trender bullish
  signal, green trend line above zero, and a completed candle closing above
  EMA 200. SHORT is the mirror (EMA 200 > 89 > 21, bearish signal, red trend
  below zero, close below EMA 21). Completed bars only; signals fill at the next
  bar's open. Parameters: `pullback_window` (4/8/12), `swing_lookback` (5/10/20).
- **BX Trender Approximation** (`bot.features.bxtrender`): public open-source
  reconstruction (QuantTherapy B-Xtrender Backtest Edition / TDX port) using
  RSI(EMA5-EMA20,15)-50, trend RSI(EMA20,15)-50, T3 signal (length 5, b 0.7),
  T3 turn bull/bear signals and green/red trend state. Clearly labelled as an
  approximation; the original Puppytherapy Pine source could not be verified
  line-for-line, so it is not claimed to reproduce TradingView exactly.
- **Exit and risk controls**: original exit is opposing BX signal (engine
  `signal` exit at next open). `RiskParams.take_profit_atr=0` disables fixed TP
  for any strategy; `15_min_trade` defaults to a swing/ATR emergency stop
  (override at signal bar), `max_holding_bars=192`, 2% default risk per trade
  (0.5%/1%/2% evaluated), and a new optional `max_daily_loss_r=3.0` UTC-day
  realized-R breaker (0 disables it for all existing strategies).
- **Dashboard**: strategy catalog with research enable/disable toggle, gate
  status, indicator/provenance labels and defaults; tester defaults per strategy
  (including TP=0); trade charts for `15_min_trade` show EMA 21/89/200 overlays,
  a BX Trender panel, EMA 89 pullback and confirmation-candle highlighting,
  emergency SL line, opposing-signal exit marker and no-fixed-TP details.
- **Measured result**: walk-forward on 70,080 real 15m bars (9 folds, 81 trials,
  train 17,280 / test 5,760 / step 5,760), realistic costs:
  - SPOT BTCUSDT: 221 OOS trades, 22.2% win rate, **-0.3878R expectancy**,
    PF 0.37 (95% CI 0.24-0.57), max DD 83.1% at 2% risk (35.3% at 0.5%),
    0/3 positive regimes, DSR 0.000, robustness 0/3 neighbours.
  - SPOT ETHUSDT: 232 OOS trades, 25.4% win rate, **-0.2396R expectancy**,
    PF 0.51, max DD 75.0% at 2% risk, 0/3 regimes, DSR 0.000.
  - USDT-FUTURES BTCUSDT: 215 OOS trades, 21.9% win rate, **-0.3815R**, PF 0.37;
    historical funding column is absent so funding cost is zero (not claimed).
  - All four six-month periods were negative on both BTC and ETH; 6m/6m
    walk-forward gave -0.331R on BTC and -0.331R on futures. Official gate
    refused (`LOW_CONFIDENCE` only because 729.99-day history is 15 minutes short
    of the 730-day threshold; every statistical criterion failed). Gate
    thresholds were not changed.

## Trade chart viewer

Interactive candlestick inspection of actual backtest trades in the dashboard.

- **Engine diagnostics (execution unchanged)**: trade rows now also persist the
  exact stop/target level paths (`stop_path`, `target_path` JSON), `exit_gap`,
  `both_levels_touched`, and cost components in R (`fees_r`, `funding_r`,
  `slippage_r`). Initial `stop_price`/`target_price` remain the original levels;
  trailing and breakeven moves are recorded in `stop_path`. No execution rule or
  decision changed; the new columns are diagnostic only.
- **Trade records and chart payloads** (`bot.analytics.trade_chart`): converts
  engine rows into browser records (direction, exact levels, sizing, risk, PnL,
  R-multiple, fees/slippage/funding, duration, trailing flags) and builds chart
  payloads from the exact OHLCV frame the engine saw, with context bars before
  entry and after exit. Validation reports use normalized 1R sizing because they
  do not persist account equity.
- **Dashboard**: Trade history browser with filters (strategy, symbol, timeframe,
  LONG/SHORT, winning/losing, exit reason) and sorting (recent, biggest winners,
  biggest losers, highest/lowest R), click-through candlestick chart modal with
  entry/exit markers, initial SL/TP lines, trailing stop/target paths, held
  window shading, signal-bar marker, previous/next navigation, and a full trade
  details panel. Tester results list their trades and open the same chart from
  the cached exact run.
- **`POST /api/trade-chart`**: enumerated compute route serving cached tester
  runs (`run_id`) or persisted validation reports (`report` stem). Still no
  execution import, no credentials, and no file writes.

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
