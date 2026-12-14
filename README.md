# bitget-signal-bot

A **notify-only** trading signal bot for Bitget (crypto spot/perp plus tokenised
stocks). It downloads historical market data, backtests strategies, validates them
out-of-sample, and sends an alert only when a setup clears a strict statistical gate.

It **never** places orders. There is no order-execution code path and no trading API
key is used or accepted. Only public market-data endpoints are called.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Data layer: symbol discovery, OHLCV sync, storage, quality + coverage report | done |
| 2 | Strategy framework + backtester (5 strategies, long and short) | done |
| 3 | Validation: walk-forward, robustness, Monte Carlo, regimes, Deflated Sharpe | done |
| 4 | Statistical signal gate + validated-strategy registry | done |
| 5 | Live scanner, dedupe/cooldown, signal log, Telegram alerts, dry-run replay | done |
| 6 | Paper-trade tracking, live-vs-backtest drift detection, scheduler, Docker | done |

Every number this project produces is a **historical out-of-sample estimate**.
Nothing here is "proven", and no output is a guarantee of future performance.

## The pipeline

```bash
# 1. Discover what is actually tradable, tagged by asset class and market
bot symbols discover --category SPOT --category USDT-FUTURES

# 2. Download / incrementally update OHLCV
bot data sync --symbol BTCUSDT --timeframe 1D --timeframe 4H

# 3. Coverage report: depth, gaps, duplicates, outliers
bot data report --show-problems

# 4. In-sample exploration only (NOT evidence of an edge)
bot backtest --symbol BTCUSDT --timeframe 1D --top 10

# 5. Walk-forward validation -> reports/<...>.html + CSVs
bot validate --symbol BTCUSDT --timeframe 1D

# 6. Apply the strict gate; --register persists the decision (pass or fail)
bot gate --symbol BTCUSDT --timeframe 1D --strategy ema_cross --register

# 7. Scan approved strategies only (dry run by default)
bot scan --replay --last-bars 500     # replay history through the live scanner
bot scan                              # scan the latest closed bar

# 8. Paper-trade tracking and drift detection
bot track
bot report-live --auto-disable

# 9. Long-running scheduler
bot serve

# 10. Read-only local dashboard
bot dashboard            # http://127.0.0.1:8765/
```

## Timeframe note: 15m is not viable here (measured)

On 2 years of real 15m BTC data (70,080 bars), **no configuration in this project
is profitable** once costs are applied:

| Cost level | Profitable configs | Best expectancy |
| --- | --- | --- |
| zero cost | 30 of 78 | +0.047R |
| fee only (12bp) | 0 of 78 | -0.181R |
| real (22bp) | 0 of 78 | -0.311R |

A round trip costs ~22bp, roughly one full median 15m bar range. The raw edge is
real but far too small to clear fees, and wider targets only reduce the drag
(-0.46R → -0.14R) without turning it positive.

Details and the full experiment in [docs/decisions.md](docs/decisions.md) D26.

### LuxAlgo's 15m playbooks

Eight LuxAlgo-family systems live in `src/bot/strategies/luxalgo.py`: six
bar-for-bar ports of public Pine scripts (opening range, 9:30 ET Fibonacci
breakout, FVG + liquidity sweep + CISD, MSS sweeps, liquidity sweeps,
trendline breaks) and two proxies for the closed Signals & Overlays and
Oscillator Matrix playbooks. On the same 70,080 BTC 15m bars, 87 configurations:
at zero cost 7 of 8 families show a tiny gross edge (+0.002R to +0.083R); at
22bp every family loses 0.42R–0.72R per trade, and walk-forward OOS is -0.50R
to -0.57R for the families with usable samples. Full inventory, provenance,
licences and numbers: [docs/luxalgo.md](docs/luxalgo.md).

## Connecting an account

Execution needs credentials; the research half never does. To connect:

1. Log in to Bitget → **API Key Management** → create a key.
   - To start safely, switch the exchange to **Demo** mode first and create a
     **Demo API key** there. Demo keys only work with `--demo`.
2. Grant **Read + Trade** only. Do **not** grant withdrawal — the bot refuses to
   start with a withdrawal-enabled key.
3. Create `.env` in the project root:

```bash
BITGET_API_KEY=your-key
BITGET_API_SECRET=your-secret
BITGET_PASSPHRASE=your-passphrase
BITGET_KEY_SCOPES=read,trade
```

4. Verify it — this **reads balances only** and never places an order:

```bash
bot connect --demo    # demo account (virtual funds)
bot connect --live    # real account
```

A successful read proves all three credentials sign correctly, because any one of
them being wrong returns 401. Nothing is placed, amended or cancelled.

Common failure modes the command reports: wrong key/secret/passphrase, a live key
used with `--demo` (or the reverse), a revoked key, or a local clock more than 30s
off server time.

## Trading (opt-in, off by default)

Execution exists but is **disabled by default**. The research half never
authenticates; only `bot trade` reads trading credentials, and only when trading
is enabled.

```bash
bot trade --dry-run          # paper: simulated locally, no network
bot trade                    # uses execution.mode from config (off/paper/demo/live)
bot trade --live             # REQUIRED in addition to mode: live in config
bot kill                     # engage kill switch, blocks all orders
bot kill --release
```

Enable demo trading by setting `execution.mode: "demo"` and adding a **Demo** API
key from Bitget (read + trade, **no withdrawal scope**) to `.env`. The bot refuses
to start with a withdrawal-enabled key.

Hard limits are enforced in code, and a breach is refused rather than clamped:
`max_notional_usdt`, `max_open_positions`, `max_daily_loss_usdt`,
`max_daily_orders`, plus a stale-signal guard.

**Read this before enabling it:** the gate currently approves nothing. A Deflated
Sharpe of 0.010 across 632 trials means the best result is indistinguishable from
selecting noise, so there is no validated signal to execute. Enabling live trading
today would not give you a working strategy; it would only remove the safety
margin.

## Dashboard

`bot dashboard` serves one page over the registry, data coverage, signal log,
generated reports and the latest validation run (with a cumulative-R curve).

It is **read-only by construction**: only `GET` is routed, `POST`/`PUT`/`DELETE`
return 405, and only `.html`/`.csv` files inside `reports/` are served, with the
path resolved and containment-checked rather than string-matched. It binds to
`127.0.0.1` by default and has no external assets, so it renders offline.


`bot scan --replay` and `bot scan` call the *same* decision function, so a replay
cannot disagree with a live run. That is a structural guarantee, not a promise.

## How strict is the gate?

It requires **all** of the following, using confidence bounds rather than point
estimates:

- >= 100 out-of-sample trades
- Wilson 95% **lower** bound on win rate >= 0.70
- positive expectancy after fees, slippage and funding
- bootstrap 95% **lower** bound on profit factor >= 1.30
- reward/risk >= 0.5 (rejects tiny-TP/huge-SL configs)
- realised drawdown and Monte Carlo 95th-percentile drawdown within limit
- profitable in >= 2 of 3 regimes, **and** today's regime works
- parameter plateau (enough neighbours, majority profitable)
- Deflated Sharpe >= 0.95 after accounting for every configuration tried

**On real BTC daily data this refuses.** 205 OOS trades, 40.0% win rate
(Wilson 33.5-46.8%), expectancy +0.029R, profit factor 1.13 (CI 0.74-1.59),
Deflated Sharpe 0.005 across 632 trials. That last number is the honest answer:
the apparent edge is indistinguishable from having tried 632 things. A gate that
approves often is not strict, it is decorative.


## Requirements

- Python 3.11+
- Works on Windows, macOS and Linux (pure `pathlib`, no shell-specific scripts)

## Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env   # then edit .env
```

## Usage

Data is written to `data/ohlcv/<CATEGORY>/<SYMBOL>/<interval>.parquet` and is
gitignored because it is large and fully reproducible from the API. The registry
is `data/registry.sqlite`.

### Verified history depth (2026-12-03)

| Series | Daily bars | 4H bars | Coverage |
| --- | --- | --- | --- |
| SPOT/BTCUSDT | 3053 | 18321 | 2018-07 → present |
| USDT-FUTURES/BTCUSDT | 2703 | 16217 | 2019-07 → present |
| SPOT/RCVCOUSDT | 37 | 136 | 2026-10 → present |

Bitget's public API is therefore sufficient for multi-year daily/4H backtesting
on crypto, but **not** on tokenised stocks, which have only weeks of history.

## Configuration

All thresholds live in `config/config.yaml` so the gate is auditable:
timeframes, symbol filters, fees/slippage/funding, walk-forward windows,
minimum trades, Wilson lower bound (0.70), min profit factor, max drawdown,
cooldown, and the Deflated Sharpe requirement. Secrets (Telegram token, chat id)
live only in `.env` and are never read from or written to YAML.

## Running in Docker

```bash
docker build -t bitget-signal-bot .
docker run --rm --env-file .env \
  -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" \
  bitget-signal-bot scan --replay --last-bars 500
```

The container runs as a non-root user and needs no trading credentials.

## Tests

```bash
pytest
ruff check .
```

273 tests. Notable ones, because they defend specific claims:

- `tests/test_lookahead.py` — stored history contains only completed bars, a
  later sync may append but never rewrite the past, and page boundaries cannot
  drop a bar (this test fails if the `endTime`-exclusive bug is reintroduced).
- `tests/test_engine.py` — a signal at bar t fills at bar t+1's open, never the
  signal bar; both-levels-in-one-bar resolves to the stop; gaps fill worse.
- `tests/test_gate.py` — a 74% observed win rate with a 0.66 Wilson lower bound
  is refused, and a 70/100 result is refused by its own confidence interval.
- `tests/test_validation_stats.py` — the Deflated Sharpe gets *worse* as more
  configurations are tried.
- `tests/test_scanner.py` — a dry-run replay and a step-by-step live scan agree,
  because they call the same function.

## Design decisions

See [docs/decisions.md](docs/decisions.md). Every non-obvious choice is recorded
there with the evidence that drove it, including the data-loss and statistics
bugs found by running the code against real data.


