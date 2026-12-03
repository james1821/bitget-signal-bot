# Changelog

Notable changes, grouped by phase. This project is research tooling: nothing here
constitutes a guarantee, and no version places orders.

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
