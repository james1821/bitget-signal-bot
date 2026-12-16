# Handover — bitget-signal-bot

Written 2026-12-14 for a fresh AI/engineer taking over. Everything below was
verified against the working tree at commit `c71b331` ("fix(web): keep the
tester's strategy list across state refreshes"), not copied from the README.
Where README/docs disagree with the code, the code wins; the disagreements are
in §12.

Repo: `https://github.com/james1821/bitget-signal-bot.git` (branch `main`, clean).

---

## 1. Read this first — the one-paragraph summary

This is a **notify-only, research-first crypto signal bot** for Bitget. It
downloads public OHLCV, backtests 18 strategy classes plus 5 named combinations
over their parameter grids, validates them walk-forward out-of-sample, and lets a
strategy produce alerts only if it clears a deliberately brutal ten-criterion
statistical gate (including a Deflated Sharpe >= 0.95 that accounts for every
configuration tried). **On current data the gate approves nothing** — the
registry holds exactly one row and it is a `fail`. That is the intended state,
not a bug.

Order execution exists (`src/bot/execution/`) but is disabled by default
(`execution.mode: "off"`), refuses withdrawal-scoped keys, and cannot reach LIVE
without both `mode: live` and `--live`. The research half never authenticates: it
reads no trading credential and reaches no order-execution code path.

If you inherit this and are tempted to "make it trade": the project has already
measured that there is no validated edge in this data set (§5). Making the gate
approve something would not create an edge, it would only remove the safety
margin. Read §6 (invariants) before touching `backtest/`, `validation/` or
`gate/`.

---

## 2. Environment and how to run it

| Item | Value |
| --- | --- |
| Language | Python, `requires-python >= 3.11` |
| Interpreter in this workspace | `.venv\Scripts\python.exe` -> **Python 3.14.5** |
| Package | `bitget-signal-bot` 0.1.0, `src/` layout, console entry `bot = bot.cli:app` |
| Tests | `pytest` -> **618 passed** (~48 s), no network used |
| Lint | `ruff check .` -> clean (line-length 100; rules `E,F,I,UP,B,SIM,RUF`) |
| Shell | Windows (cmd/PowerShell); no shell-specific scripts anywhere |
| Generated data | `data/` and `reports/*` gitignored; `.venv/` gitignored |

```bash
# setup
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env

# verify
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check .
```

Dependencies are **pinned exactly** in `pyproject.toml` (httpx 0.29.0, numpy
2.5.5, pandas 3.1.2, pyarrow 26.0.1, pydantic 2.14.4, pydantic-settings 2.16.3,
python-dotenv 1.2.4, PyYAML 6.0.4, rich 15.0.0, scipy 1.18.1, SQLAlchemy 2.1.9,
statsmodels 0.15.0, typer 0.29.3, APScheduler 3.11.3; dev: pytest 9.2.0, ruff
0.17.6). Update deliberately, never automatically — the file says so and
reproducibility is a stated project value.

Secrets live in `.env` only, never in YAML, never committed:
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, optional `BITGET_BASE_URL`. Trading
keys (`BITGET_API_KEY`, `BITGET_API_SECRET`, `BITGET_PASSPHRASE`,
`BITGET_KEY_SCOPES`) are needed **only** for demo/live execution.

---

## 3. CLI surface (`src/bot/cli.py`, 19 commands + 2 sub-apps)

```
bot version
bot symbols discover --category SPOT --category USDT-FUTURES [--asset-class crypto] [--limit N]
bot data sync    --symbol BTCUSDT --timeframe 1D --timeframe 4H [--max-pages N] [--backfill-days N] [--limit-symbols N]
bot data report  [--show-problems] [--output coverage.csv]
bot backtest     --symbol BTCUSDT --market SPOT --timeframe 1D [--strategy X] [--top N] [--min-trades N] [--output x.csv]
bot validate     --symbol BTCUSDT --timeframe 1D [--train-bars] [--test-bars] [--step-bars] [--mc-runs] [--no-robustness]
bot gate         --symbol BTCUSDT --timeframe 1D [--strategy ema_cross] [--register] [--validity-days N]
bot registry     [--expire] [--limit N]
bot scan         [--replay --last-bars 500] [--dry-run/--live]
bot signals      [--limit N]
bot telegram-listen [--once]
bot track        [--limit N]
bot report-live  [--min-closed 20] [--auto-disable]
bot serve                                    # long-running scheduler
bot dashboard    [--host 127.0.0.1] [--port 8765] [--open/--no-open]
bot trade        [--live] [--dry-run] [--market] [--timeframe] [--equity] [--risk-pct]
bot kill         [--release] [--reason ...]
bot connect      [--demo|--live]             # READ-ONLY credential check
```

`_setup_logging()` silences httpx at WARNING because its INFO lines render as red
error blocks in PowerShell; `--verbose` reveals them. Wide tables are widened for
non-TTY output.

Canonical research pipeline, in this order:

1. `symbols discover` -> 2. `data sync` -> 3. `data report --show-problems` ->
4. `backtest` (in-sample, exploration only) -> 5. `validate` (the only OOS record
the gate trusts) -> 6. `gate --register` (persists pass **or** fail) ->
7. `scan --replay` then `scan` -> 8. `track` -> 9. `report-live` -> 10. `serve`.

---

## 4. Module map — what each file is for

Line counts are approximate and are there to tell you how big a file is before
you open it.

```
src/bot/
  cli.py            1213  All commands. Parses, prints, delegates; no business logic.
  config.py          141  Pydantic models mirroring config/config.yaml (Data/Costs/Validation/
                          Gate/Execution/Notification) + Secrets (env only). Missing file -> defaults.

  data/
    client.py        231  Bitget v3 public client: rate limit, retries (a 4xx is never retried),
                          server_time(), instruments(), candles(), history_candles(), funding rate.
    intervals.py      62  INTERVAL_MS; canonical_interval() (Bitget is case-sensitive: "4h" -> HTTP
                          400); supports_reality().
    symbols.py       168  Market/AssetClass enums, Instrument, parse_instrument(), classify()
                          (ETF branch BEFORE the reality branch -- every etf spot pair is also
                          isReality=yes), discover(), filter_instruments().
    sync.py          257  Incremental Parquet sync. Pages history-candles BACKWARDS; endTime is
                          EXCLUSIVE; forming bars always dropped. Three real data-loss bugs are
                          documented in the docstring; truncation is loud, never silent.
    storage.py        85  Parquet read/write, bars_to_frame(), merge_frames() (newest wins),
                          write_manifest()/read_manifest() -> data/instruments.json.
    quality.py       194  check_frame() (depth, gaps, missing, dupes, zero-volume, outliers),
                          coverage_table()/coverage_view(), MIN_BARS_FOR_VALIDATION.
    catalog.py       168  Whole exchange listing cached to data/catalog.json; search() feeds the
                          dashboard picker; refresh() hits the network.

  features/
    indicators.py     56  ema, sma, rsi, atr, donchian, bollinger, ...
    advanced.py      123  adx, keltner, zscore, macd, supertrend helpers.
    regimes.py        45  label_regimes() -> bull / bear / sideways.

  strategies/          18 classes + 5 combos. Grid sizes measured on the installed build:
    base.py          293  Strategy ABC, ParamSpec, grid(), RiskParams (stop/tp/trail/breakeven/
                          cooldown/min_risk_cost_multiple/holding/intrabar priority + presets),
                          Signals(position + optional per-bar stop/tp overrides), Candidate,
                          build_candidates().
    ema_cross              12   rsi_reversion 27   donchian_breakout  4
    bollinger              18   momentum_vol  18
    extended.py      165  supertrend 12, adx_trend 6, keltner 12, zscore_reversion 9,
                          macd_momentum 6, regime_trend 18 (EMA direction gated on the detected
                          regime, flat in sideways including warm-up)
    combined.py      219  5 presets: trend_and_reversion, trend_pair, breakout_momentum,
                          reversion_pair, all_five (consensus / weighted / majority rules)
    luxalgo.py       763  8 LuxAlgo families: ports lux_orb 27, lux_fib_0930 9, lux_fvg_cisd 9,
                          lux_mss_sweep 9, lux_liquidity_sweep 6, lux_trendlines_breaks 9;
                          labelled proxies lux_so_trend_proxy 12, lux_hyperwave_pullback_proxy 6
    __init__.py       91  STRATEGIES dict + COMBOS: the single enumeration point. With the
                          default risk grid all_candidates() builds **229 candidates** (one risk
                          preset); the 632-trial figures in reports used a wider risk grid.

  backtest/
    engine.py        379  Hand-written deterministic single-position engine. THE file to read.
    costs.py          77  Costs (fee/slippage/funding), apply_slippage (always adverse),
                          funding_series (zeros where no funding column exists).
    metrics.py       136  compute_metrics(): trades, win rate, PF, expectancy_r, max_dd_pct,
                          sharpe, exposure, reward_risk, fees_paid, funding_paid.
    runner.py        119  warmup_bars() per strategy, run_candidate(), run_many(), results_table().
    data.py           40  load_frame() from Parquet, available_series(), is_perp(),
                          DataNotFoundError.

  validation/
    walkforward.py   284  fold_windows(), walk_forward(): select on train, report only on the next,
                          unseen test window; warm-up comes from before each test window.
    pipeline.py      253  validate(): OOS -> regimes -> Monte Carlo -> robustness -> DSR ->
                          ValidationReport (summary_rows(), as_dict()).
    stats.py         155  wilson_interval, bootstrap_ci, expected_max_sharpe,
                          deflated_sharpe_ratio, probabilistic_sharpe, bonferroni_threshold,
                          profit_factor_lower_bound.
    montecarlo.py    116  Resamples trade order; fixed-fractional R; drawdown/ruin probabilities.
    regimes.py        95  attach_regimes(), evaluate_regimes() (needs a meaningful sample).
    robustness.py    147  One-step neighbour sweep; a plateau is required.
    report.py        174  HTML + CSV writer ->
                          reports/<MKT>_<SYM>_<TF>.{html, _folds.csv, _summary.csv, _trades.csv}

  gate/
    gate.py          350  evaluate_gate(): ten criteria, all required, no weighting, no partial
                          approval. Verdict: pass / fail / low_confidence.
    models.py        161  SQLAlchemy: validated_strategies + signals; WAL + foreign keys; dedupe
                          is a UNIQUE index (a DB constraint, not application logic).
    registry.py      362  fingerprint(), register(), expire_stale(), live_strategies(),
                          record_signal(), last_signal_for(), recent_signals(). StrategySnapshot /
                          SignalSnapshot are detached plain copies (avoids DetachedInstanceError).

  signals/
    scanner.py       245  evaluate_strategy() (pure decision), scan_once(), replay() -- replay and
                          live share ONE function: the dry-run guarantee. in_cooldown().
    dispatch.py      103  Persist the signal BEFORE delivery; dedupe via the unique key; dry-run
                          still logs, so the log and dedupe behave exactly as they would live.
    paper.py         262  resolve_outcome() (stop wins when a bar holds both levels; gaps fill at
                          the open), update_outcomes(), weekly_report(), auto_disable_drifted().
                          Only `drift` (>= 20 closed trades AND live win rate below the backtest's
                          own lower bound) may auto-disable; `insufficient` never does.
    scheduler.py     103  Cron per timeframe; 1D fires 16:0x UTC = 00:00 UTC+8, Bitget's daily
                          boundary. coalesce=True + misfire_grace_time=900 so a sleeping laptop
                          runs once on wake. Maintenance every 6 h.

  notify/
    telegram.py       82  Plain httpx sendMessage/getUpdates; token never logged; 4096-char cap.
    format.py         70  Alert text: side, symbol, tf, entry/stop/target, OOS win rate + CI,
                          trades, expectancy, PF, regime, "historical estimate, not a guarantee".
    commands.py       90  Telegram /status and /signals polling.

  execution/              OPT-IN. Research code never imports this.
    safety.py        151  TradingMode ladder off/paper/demo/live, TradingSecrets (env only),
                          withdrawal refusal, ExecutionLimits (breach raises), resolve_mode()
                          two-key LIVE, stale_signal_guard().
    client.py        248  Signed client: base64(hmac_sha256(secret, ts+METHOD+path+"?"+qs+body)),
                          signature built from the exact query string sent; demo key +
                          paptrading:1 header; clock sync; verify_connection() reads balances only.
    brokers.py       249  PaperBroker (local) / live broker; KillSwitch file.
    executor.py      191  build_executor(); chain = kill switch -> mode -> credentials ->
                          staleness -> sizing -> limits -> broker.

  analytics/
    report.py        484  Interactive-tester analytics: win rate + CI, implied sizing, leverage
                          ladder 1/2/3/5/10 (ruinous levels included on purpose), realised TP/SL,
                          buy-and-hold comparison, year / date-range / first-N-trades slicers.

  web/
    server.py        320  stdlib ThreadingHTTPServer on 127.0.0.1:8765. GET routes plus FOUR POST
                          routes (/api/backtest, /api/catalog, /api/catalog/refresh, /api/sync);
                          PUT/DELETE/PATCH -> 405; request bodies always fully drained before
                          replying; report files served only after resolve() +
                          is_relative_to(reports_dir).
    tester.py        239  POST /api/backtest allow-list validation (known strategies, declared
                          param keys, boundary-checked numbers). Imports no execution/credential
                          module -- a test asserts this.
    state.py         215  build_state(): registry rows, coverage, signals, reports, latest validation.
    template.py     1042  The entire single-page dashboard (HTML+CSS+JS inline, no external assets).
                          Panels: symbol picker + sync queue, strategy tester, latest validation +
                          cumulative-R curve, validated strategies, coverage, signal log, reports.
    sync_service.py  175  Queued background symbol sync behind the dashboard.
  docs/tour.html     635  Static product tour, served at /tour.

scripts/lux_cost_ladder.py  75  Regenerates reports/luxalgo_15m_costs.csv.
```

### Tests (25 files, 618 tests) — the ones that defend specific claims

| File | Defends |
| --- | --- |
| `test_lookahead.py` | Stored history holds only completed bars; a later sync may append but never rewrite the past; page boundaries cannot drop a bar (fails if the `endTime`-exclusive bug returns). |
| `test_engine.py`, `test_engine_exits.py` | Fill at t+1 open, never the signal bar; both levels in one bar -> stop; gaps fill worse; trail/breakeven causal (prefix-recompute); overrides read from the signal bar. |
| `test_gate.py` | A 74% win rate with a 0.66 Wilson lower bound is refused; 70/100 is refused by its own confidence interval. |
| `test_validation_stats.py` | Deflated Sharpe gets *worse* as more configurations are tried. |
| `test_scanner.py` | Dry-run replay and step-by-step live scan agree (same function). |
| `test_execution.py` | Signature vs an independently computed HMAC; 401 never retried; every guard fails closed. |
| `test_dashboard.py`, `test_dashboard_js.py` | Only enumerated POST routes exist; traversal refused; the tester never imports `bot.execution` or `TradingSecrets`. |
| `test_15m_search.py`, `test_luxalgo.py` | Pins the negative 15m result (with its cost arithmetic) and the ports' contracts. |
| `test_tester.py` | Request-validation surface of the dashboard tester. |
| `test_paper.py` | Paper resolution uses the same pessimistic intrabar rules; drift auto-disable requires evidence. |

---

## 5. Measured state — what is actually true today

### 5.1 Registry (`data/registry.sqlite`, WAL)

Tables: `validated_strategies` (1 row), `signals` (**0 rows**). The single row is
a recorded **failure**, kept as an audit trail:

```
market SPOT   symbol BTCUSDT   timeframe 1D   strategy ema_cross
params {"fast": 12, "slow": 89}   stop_atr 2.0  tp_atr 4.0  holding 48  atr_n 14
fingerprint SPOT|BTCUSDT|1D|ema_cross|fast=12,slow=89      status: fail
os_trades 131      win_rate 0.3588   (Wilson 0.2817 - 0.4439)
expectancy_r +0.1040   profit_factor 1.216   pf_lower 0.800
max_drawdown_pct 8.69  deflated_sharpe 0.0584  trials 96
regimes_positive 2     current_regime bear      history_days 3052
validated_at 2026-12-03 08:47   valid_until 2026-12-17
notes: win_rate_wilson_lower=0.2817; profit_factor_lower=0.8;
       current_regime_works=bear; parameter_robustness=False; deflated_sharpe=0.0584
```

Consequence: `bot scan` exits 0 with "No live strategies in the registry"; `bot
trade` exits 0 with "nothing to execute". Both are correct behaviour.

### 5.2 Multi-strategy sweep, BTC 1D

`reports/SPOT_BTCUSDT_1D_summary.csv` — 5 strategies, **632 configurations, 8
folds, 79 OOS trades**, win 40.5% (Wilson 30.4-51.5%), expectancy **+0.098R**,
PF 1.26 (CI 0.72-2.19), maxDD 5.4%, **DSR 0.010**, robustness FAIL (only 3
neighbours). The DSR is the honest number: the apparent edge is
indistinguishable from having tried 632 things.

### 5.3 15m is not viable at retail costs (measured, not assumed)

On 70,080 real BTC 15m bars, 78 configs:

| Cost level | Profitable configs | Best expectancy |
| --- | --- | --- |
| zero cost | 30 of 78 | +0.047R |
| fee only (12bp) | 0 of 78 | -0.181R |
| real (22bp) | 0 of 78 | -0.311R |

LuxAlgo families on the same bars, 87 configs (`reports/luxalgo_15m_costs.csv`):
at zero cost 7 of 8 families show a tiny gross edge (+0.002R to +0.083R); at
maker 12bp every family is negative (best -0.132R); at taker 22bp every family
loses **-0.43R to -0.72R**. Walk-forward OOS for `lux_orb`: 3,240 trades, 30.6%
wins, **-0.54R**, DSR 0.000, 100% ruin probability. Source of truth:
`docs/luxalgo.md` and `docs/decisions.md` D26.

### 5.4 Strategy-family lessons already learned

`_msg3.txt` records the five-strategy batch: every in-sample edge decays out of
sample (supertrend +0.270R -> +0.035R; adx +0.368R -> +0.148R; keltner +0.259R ->
+0.129R; macd +0.148R -> +0.055R; zscore -0.130R -> -0.178R); all fail the gate.
`CHANGELOG.md` records the profitability pass: the closest cases are
`momentum_vol` with trailing exits on BTC 1D (+0.21R, PF-lower 1.23 vs 1.30
required, DSR 0.31 vs 0.95) and `trend_and_reversion` (+0.22R). **The binding
constraints are always `profit_factor_lower` and `deflated_sharpe`, never the
win-rate test.**

### 5.5 Data on disk (gitignored, reproducible with `bot data sync`)

```
SPOT/BTCUSDT           15m, 1H, 4H, 1D   2018-07 -> present (3,053 daily / 18,321 4H bars)
USDT-FUTURES/BTCUSDT   15m, 1H, 4H, 1D   2019-07 -> present (2,703 daily / 16,217 4H bars)
SPOT/XRPUSDT           1H, 1D            USDT-FUTURES/XRPUSDT  1H, 1D
SPOT/RCVCOUSDT         1D, 4H            37 daily bars -- tokenised stock, too thin to validate
USDT-FUTURES/NVDAUSDT  1D                likewise short
data/catalog.json      1.0 MB  cached exchange listing
data/instruments.json  1.2 MB  instrument manifest (asset class, is_reality) used by `data report`
data/registry.sqlite + -shm / -wal
```

Reports present: `SPOT_BTCUSDT_1D.*`, `SPOT_BTCUSDT_15m.*`,
`luxalgo_15m_insample.csv`, `luxalgo_futures_15m_insample.csv`,
`luxalgo_15m_costs.csv`, and `lux_wf_<family>_folds/summary.csv` for all eight
LuxAlgo families.

---

## 6. Invariants you must not break

Structural, tested, and the reason the project's claims are believable. Changing
any one requires updating a test **and** the docs.

1. **Fill at next open.** A signal computed on bar `j-1` fills at bar `j`'s open
   (`engine.py` step 1). Pinned by `test_engine.py`.
2. **Pessimistic intrabar.** If a bar contains both stop and target, the stop is
   assumed to have hit (`intrabar_priority="stop_first"`). Gaps through a level
   fill at the open, so a loss can exceed 1R — in the engine *and* in paper
   tracking.
3. **Causal trailing / breakeven.** The stop used on bar `j` derives only from
   bars `< j`; bar `j`'s extreme is folded in *after* every decision for bar `j`.
   Pinned by prefix-recompute tests.
4. **Only completed bars.** The newest forming candle is always dropped
   (`completed_bars`, `_closed_bars`). A later sync may append but never rewrite
   the past.
5. **One decision function.** `replay()` and `scan_once()` both call
   `evaluate_strategy()`, so a dry run cannot disagree with a live run.
6. **Log before delivery.** The signal row is written before Telegram is
   attempted; dedupe is a UNIQUE index, so racing scanners still cannot
   double-alert.
7. **The gate has no partial approval.** Every criterion must pass; a refusal
   lists what failed and by how much.
8. **Confidence bounds, not point estimates.** Wilson lower bound, bootstrap PF
   lower bound, Monte Carlo p95 drawdown, Deflated Sharpe with the true trial
   count.
9. **Deflated Sharpe uses per-trade (not annualised) Sharpe.** Annualising first
   inflates every result and defeats the correction.
10. **Execution is opt-in and fails closed.** `mode: off` default; LIVE needs the
    config **and** `--live`; withdrawal-scoped keys are refused; caps raise
    `LimitBreached` instead of clamping; the kill switch is a file.
11. **The dashboard cannot trade or mutate anything that matters.** Four
    enumerated POST routes, none able to trade or read credentials (asserted by
    test); report files only served after `resolve()` + `is_relative_to()`.

---

## 7. The gate, criterion by criterion (`gate/gate.py`, thresholds in config)

| # | Criterion | Threshold (config default) |
| --- | --- | --- |
| 1 | `os_trades` | >= 100 out-of-sample trades |
| 2 | `win_rate_wilson_lower` | Wilson 95% **lower** >= breakeven implied by realised avg win/loss **+ 0.05**, and >= 0.25 absolute floor (`win_rate_mode: breakeven`; `absolute` restores the old flat 0.70) |
| 3 | `expectancy_after_costs` | > 0.0 R net of fees + slippage + funding |
| 4 | `profit_factor_lower` | bootstrap 95% lower bound >= 1.30 |
| 5 | `reward_risk` | >= 0.5 (rejects tiny-TP/huge-SL) |
| 6 | `max_drawdown_realised` | <= 25% at `risk_per_trade: 0.01` |
| 7 | `max_drawdown_monte_carlo_p95` | <= 25% |
| 8 | `regimes_positive` | >= 2 of 3 |
| 9 | `current_regime_works` | today's regime must have positive historical expectancy |
| 10 | `parameter_robustness` | neighbour plateau (enough neighbours, majority profitable) |
| 11 | `deflated_sharpe` | >= 0.95 after accounting for the trial count |
| - | `history_days` | >= 730, else the verdict downgrades to `low_confidence` rather than a plain failure |

Criterion 2 note: the flat-0.70 test was *wrong*, not merely strict — a 2R trend
system breaks even at ~33% wins, so no trend strategy could ever pass it.
Breakeven-relative mode makes the test correct, not easier: PF-lower and DSR are
unchanged and are what actually binds. Reverting it means zero trend strategies
forever.

**Costs**: taker 6bp, maker 2bp (`use_maker_fee: false`), slippage 5bp -> ~22bp
round trip. Funding is modelled per bar on perpetuals, but Bitget exposes only 90
days of funding history, so older perp bars are charged zero — this understates
cost on multi-year perp backtests and must be disclosed wherever
funding-adjusted numbers are published.

**Walk-forward**: train 1000 / test 250 / step 250 bars; `min_train_trades: 10`
(deliberately far below the 100 OOS requirement — using 100 on a single train
window starves selection and yields zero OOS trades); Monte Carlo 1000 runs;
`random_seed: 42`.

---

## 8. Data-layer quirks you will meet again

- Public v3 API only; no auth anywhere in the research half.
- `history-candles` = 100 rows/page, all history. `candles` = 1000 rows/page but
  only a rolling ~90 days (silently empty for older ranges). **Backfill uses
  `history-candles` exclusively, paging backwards.**
- `endTime` is **exclusive** -> resume at the oldest row received, not
  `oldest - step` (that skipped exactly one bar per page: 177 gaps over 178 pages
  in observed data).
- Interval labels are case-sensitive: `4H` works, `4h` -> HTTP 400.
- `max_pages: 400` — 8 years of 4H is ~176 pages; a lower budget truncates
  history and the sync says so loudly ("history is INCOMPLETE").
- Tokenised stocks / reality symbols: only 1m/5m/15m/1H/4H/1D, `market` candles
  only, and weeks of history -> they can never reach 100 OOS trades.
- Early-2018 spot is genuinely sparse exchange-side (14 bars inside a 43-bar
  window); the quality report surfaces it rather than treating it as a bug.
- `launchTime` sentinels (`''`, `-1`, `0`) mean "unknown" -> normalised to `None`.

---

## 9. Execution layer (present, disabled) — read before touching

Chain per order: **kill switch -> mode -> credentials -> signal staleness ->
sizing -> risk limits -> broker.**

- `mode: off` (default) -> `paper` (local simulation, no network) -> `demo`
  (Bitget Demo API key + `paptrading: 1` header) -> `live` (also needs
  `bot trade --live`).
- `TradingSecrets.assert_safe()` refuses any key declaring `withdraw` scope.
- `ExecutionLimits`: `max_notional_usdt 100`, `max_open_positions 1`,
  `max_daily_loss_usdt 25`, `max_daily_orders 20`, `max_slippage_bps 50`,
  `max_signal_age_minutes 2880`. A breach raises `LimitBreached`; nothing is
  silently clamped, because a clamped order is not the position the strategy
  believes it holds.
- Kill switch: the `data/KILL_SWITCH` file, via `bot kill` / `bot kill --release`.
- `bot connect --demo|--live` reads balances only (a successful read proves the
  signature, since any wrong component returns 401) and reports clock drift
  (Bitget rejects more than 30 s of drift).
- **Nothing here has been exercised in the field**: the gate approves nothing, so
  `bot trade` always exits early. Treat it as plumbing with 40 unit tests.

---

## 10. Dashboard (`bot dashboard` -> http://127.0.0.1:8765/)

Stdlib `http.server`, no framework, no external assets, renders offline. Serves
`/`, `/api/state`, `/reports/<file>`, `/tour`, `/api/sync` (GET), and POSTs to
the four enumerated routes.

The single cheapest improvement is to give the UI's validate action a real route:
a per-symbol "is this series usable?" reader over stored Parquet coverage, no
execution import, no network. That check is exactly what would have surfaced the
`current_regime_works` and thin-history failures earlier. See §11 gap 1.

---

## 11. Known gaps and honest limits

1. **`/api/catalog/validate` is called by the dashboard but does not exist.** It
   is absent from `server.ROUTES`, so it returns 405 and the UI's validate action
   does nothing. Implement it or remove the call from `template.py`.
2. **Funding is not stored for perp data, so perp backtests charge zero
   funding.** `funding_series()` reads a `funding_rate` column that `sync.py`
   never writes. Combined with the 90-day API limit this is the **largest known
   modelling gap**; read perp expectancy as an upper bound.
3. **`/api/sync` enqueues real downloads**, so "the dashboard is read-only" is
   false as stated — it is *trade*-read-only and makes public network calls. Fix
   the wording in README, the `server.py` docstring and the CHANGELOG, not the
   behaviour.
4. **Only two crypto symbols have deep history** (BTC, XRP), plus very short
   tokenised-stock series. No portfolio-level claim is supportable yet.
5. **Tokenised stocks can never pass** the 100-trade gate; they are reported
   `low_confidence` by design. Do not loosen the gate for them.
6. **`_msg3.txt`** is a stray tracked draft commit message; delete it or fold it
   into the CHANGELOG.
7. **The scheduler supports 1H/4H/1D only** (`CLOSE_OFFSET_MINUTES`); asking
   `serve` for 15m raises `ValueError`. Intentional, given §5.3.
8. **`--register` requires exactly one `--strategy`** and persists failures as
   well as passes — intentional, so the audit trail includes refusals.
9. **Everything is `pathlib`**; do not add shell scripts (the project claims
   Windows/macOS/Linux parity and the tests assume it).
10. **Registry approvals expire** (14 days by default). A stale approval stops
    alerting without anyone disabling it — that production failure mode is the
    one being defended against, so do not make expiry manual.
11. **Backtests are single-position, one-symbol-at-a-time.** There is no
    cross-symbol exposure, no correlation and no capital-allocation model. Any
    live sizing assumption of "one R at a time per symbol" is untested
    in combination.

---

## 12. Documentation drift — fix before trusting the docs

The code is the truth; these places disagree with it today.

1. **"The dashboard is GET only / POST returns 405" is false.** There are four
   POST routes (`/api/backtest`, `/api/catalog`, `/api/catalog/refresh`,
   `/api/sync`). `server.py`'s own module docstring says "exactly ONE POST
   route", `ROUTES` contains four, and README says POST returns 405. Three
   sources, three different claims. The accurate statement is: **four
   enumerated POST routes, none of which can trade or read credentials.**
2. **README says 273 tests.** The suite collects 618.
3. **README presents the gate's win-rate test as a flat "Wilson lower >= 0.70".**
   The default is breakeven-relative with a 0.25 floor (`win_rate_mode:
   breakeven`); the flat test is only reachable via `win_rate_mode: absolute`.
   The CHANGELOG documents the change; the README was never updated.
4. **README's BTC numbers do not match the registry.** README quotes 205 OOS
   trades, 40.0% win rate, +0.029R, DSR 0.005 across 632 trials; the registry row
   and `reports/SPOT_BTCUSDT_1D_summary.csv` describe different runs (131 trades
   / +0.104R / DSR 0.058 in the registry; 79 trades / +0.098R / DSR 0.010 in the
   summary CSV). All three are real historical runs, none is "the" number. Pick
   one canonical artefact and cite its file path, or add dates to every quoted
   figure.
5. **README's "Verified history depth (2026-12-03)" table** lists only SPOT/BTC,
   perp/BTC and RCVCO, while disk holds XRP and NVDA series too. Minor, but the
   table is presented as complete.

---

## 13. What to do next, in priority order

1. **Fix the documentation drift in §12.** It is the cheapest way to stop the
   next person inheriting a false belief about what is safe.
2. **Close the funding gap** (§11.2). Fetch `history-fund-rate`, store it as a
   `funding_rate` column during perp sync, then re-run any perp validation whose
   numbers were ever quoted. Until then, treat perp expectancy as an upper bound.
3. **Give `/api/catalog/validate` a real implementation** (§11.1) — a read-only
   coverage usability check.
4. **Widen the symbol universe** before drawing any cross-market conclusion.
   Two deep crypto series cannot support a claim about markets.
5. **If you want to hunt for an edge**, the honest constraints are already
   measured: 15m is dead at retail costs (§5.3); in-sample edges decay hard
   (§5.4); the binding gate criteria are PF-lower and DSR, not win rate (§7).
   Any change should be judged by whether it moves **OOS DSR with the true trial
   count**, not by an improved in-sample expectancy.
6. **Do not loosen the gate to make output appear.** The project's stated
   position, recorded across `docs/decisions.md`, `CHANGELOG.md` and the README,
   is that a gate which approves often is decorative.

---

## 14. Working agreements / style of the codebase

If you are an AI making changes, match what is already there:

- **Comments explain *why*, and cite evidence** ("177 gaps over 178 pages
  observed", "`4h` returns HTTP 400"). Do not add comments that restate the code.
- **Every non-obvious decision goes into `docs/decisions.md`** with a `D<n>`
  heading, a date, and the evidence that drove it.
- **Claims are measured, not asserted.** Negative results are written down and
  kept (15m, LuxAlgo, supertrend) because they prevent wasted rework.
- **Tests defend claims, not coverage.** Each notable test pins a specific
  failure mode that actually occurred or would silently corrupt results.
- **Pessimism is the default** in any simulation choice (stop first, gaps fill
  worse, costs always on, no frictionless mode).
- **Commit messages** are conventional-commits style with a body explaining
  rationale and the measured numbers (`_msg3.txt` is a real example of the
  house style).
- Before finishing any change: `pytest` green and `ruff check .` clean. Both are
  fast (~50 s and <1 s), so there is no excuse to skip them.

---

## 15. Quick file index by task

| I want to... | Open |
| --- | --- |
| Understand the backtest execution model | `src/bot/backtest/engine.py` (docstring first) |
| Know what makes a signal alert-eligible | `src/bot/gate/gate.py` + `config/config.yaml` |
| See why a gate run refused | `data/registry.sqlite` -> `validated_strategies.notes`, or `reports/*_summary.csv` |
| Add a strategy | `src/bot/strategies/<name>.py`, register in `strategies/__init__.py`, add `warmup_bars` handling in `backtest/runner.py` |
| Change costs | `config/config.yaml` -> `costs`, consumed by `backtest/costs.py` |
| Change walk-forward windows | `config/config.yaml` -> `validation`, consumed by `validation/walkforward.py` |
| Touch data download logic | `src/bot/data/sync.py` (read the docstring, then `tests/test_lookahead.py`) |
| Change what the dashboard shows | `src/bot/web/state.py` + `src/bot/web/template.py` |
| Add a dashboard compute endpoint | `src/bot/web/server.py` `ROUTES` + `src/bot/web/tester.py` (`tests/test_dashboard.py` will fail if it can reach execution) |
| Change alert text | `src/bot/notify/format.py` |
| Understand safety limits | `src/bot/execution/safety.py` + `src/bot/execution/executor.py` |
| Re-run the 15m cost ladder | `scripts/lux_cost_ladder.py` |
| Understand the LuxAlgo ports and their provenance/licences | `docs/luxalgo.md` |
| Understand why something is built oddly | `docs/decisions.md` (D1-D26) |
