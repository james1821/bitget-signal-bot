# bitget-signal-bot

A **notify-only** trading signal bot for Bitget (crypto spot/perp plus tokenised
stocks). It downloads historical market data, backtests strategies, validates them
out-of-sample, and sends an alert only when a setup clears a strict statistical gate.

It **never** places orders. There is no order-execution code path and no trading API
key is used or accepted. Only public market-data endpoints are called.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Data layer: symbol discovery, OHLCV sync, storage, quality + coverage report | in progress |
| 2 | Strategy framework + backtester | not started |
| 3 | Validation (walk-forward, Monte Carlo, regimes, multiple-testing) | not started |
| 4 | Statistical signal gate + validated-strategy registry | not started |
| 5 | Live scanner + Telegram alerts | not started |
| 6 | Paper-trade tracking + hardening | not started |

Every number this project produces is a **historical out-of-sample estimate**. Nothing
here is "proven", and no output is a guarantee of future performance.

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

```bash
bot --help

# Discover what is actually tradable, tagged by asset class and market
bot symbols discover --category SPOT --category USDT-FUTURES --limit 20

# Download / incrementally update OHLCV (crypto + tokenised stocks)
bot data sync --symbol BTCUSDT --symbol RCVCOUSDT --timeframe 1D --timeframe 4H

# Coverage report: history depth, gaps, duplicates, outliers per series
bot data report --show-problems
```

Data is written to `data/ohlcv/<CATEGORY>/<SYMBOL>/<interval>.parquet` and is
gitignored because it is large and fully reproducible from the API.

### Verified history depth (2026-12-03)

| Series | Daily bars | 4H bars | Coverage |
| --- | --- | --- | --- |
| SPOT/BTCUSDT | 3053 | 18321 | 2018-07 → present |
| USDT-FUTURES/BTCUSDT | 2703 | 16217 | 2019-07 → present |
| SPOT/RCVCOUSDT | 37 | 136 | 2026-10 → present |

Bitget's public API is therefore sufficient for multi-year daily/4H backtesting
on crypto, but **not** on tokenised stocks, which have only weeks of history.

## Tests

```bash
pytest
ruff check .
```

Includes a mandatory look-ahead/leakage suite (`tests/test_lookahead.py`) that
proves stored history contains only completed bars and that a later sync can
append but never rewrite the past.

## Design decisions

See [docs/decisions.md](docs/decisions.md). Every non-obvious choice about the
Bitget API, paging, or the cost model is recorded there with the evidence that
drove it — including three data-loss bugs found by testing against live data.

