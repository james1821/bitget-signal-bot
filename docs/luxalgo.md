# LuxAlgo on 15-minute charts: what exists, what is public, what it measures

This note collects the public LuxAlgo surface (products, library, strategy
videos), records which parts are reproducible, and reports what the reproducible
parts do on 70,080 real BTC 15m bars. It is the companion to
[`src/bot/strategies/luxalgo.py`](../src/bot/strategies/luxalgo.py) and
[`tests/test_luxalgo.py`](../tests/test_luxalgo.py).

Short answer: **LuxAlgo does not sell a "15-minute algorithm".** It sells
indicator toolkits, and the 15-minute "algorithms" on YouTube are third-party
playbooks built on those toolkits (usually affiliate content) plus demos of
Vela's Quant agent. The rule-based parts can be ported and tested; the flagship
signal engines cannot, because their source is not published.

## 1. What LuxAlgo actually ships

| Product | What it is | Source available? |
| --- | --- | --- |
| **Vela** | Charting platform (`vela.luxalgo.com`): charts, orderflow, replay, paper trading, journal, brokers, alerts | Core is open source: `LuxAlgo/Vela`, Apache-2.0 |
| **PineTS** | Pine Script runtime in TypeScript, used by Vela and sold as an engine | Open source: `LuxAlgo/PineTS`, AGPL-3.0 |
| **Quant** | Coding agent inside Vela; describe a strategy and it builds/backtests it | Closed service |
| **Library** | 851 indicators plus concept pages, Pine source | Published LuxAlgo scripts: CC BY-NC-SA 4.0; curated imports keep their own licences |
| **Signals & Overlays™** | Flagship signal toolkit: Confirmation/Contrarian signals, Smart Trail, candle colouring, ML classifier, presets, dashboard | **Closed** — "runs in Quant", no source served |
| **Price Action Concepts™** | Market structure, order blocks, FVGs, liquidity, premium/discount | **Closed** |
| **Oscillator Matrix™** | HyperWave, Smart Money Flow, Overflow, divergences, reversals | **Closed** |
| **Backtester (S&O / PAC / OSC)** | Strategy wrappers for the three toolkits, with sensitivity optimisation | **Closed** |
| **Edge Stats / Prop Firm Sim / Trade Journal / Trade Relay / Broker SDK / MCP server** | Open statistics, prop-firm simulation, journal, alert relay, broker schema, MCP tools | Open source (MIT unless noted) |

The open-source organisation also publishes `edge-stats`, `whale-options`,
`market-trackers`, `market-trackers-data`, `prop-firm-sim`, `trade-journal`,
`broker-sdk`, `trade-relay`, `luxalgo-mcp-server`, `Vela-pinets` and `pinets-cli`.
The Library's own licence page states: all indicators published by LuxAlgo are
CC BY-NC-SA 4.0; trading your own account is not commercial use, but selling,
paid redistribution or embedding in a paid product is.

### The "15-minute" material that actually exists

1. **Gold 15m — Signals & Overlays** (third-party video). Exact rules:
   Smart Trail blue; **strong** buy (`+`) signal; green candle; enter at close;
   stop below the signal; take half at the first blue exit cross, move stop to
   breakeven, take the rest at the second cross. Mirror for shorts.
   Settings shown: Confirmation + Exits, sensitivity 21, Smart Trail length 4,
   candle colouring Confirmation Simple, classifier off, no preset.
2. **Nasdaq 15m — Signals & Overlays + Oscillator Matrix + SMA(40)**.
   Uptrend = green candles above the 40 SMA; valid pullback = candle touches or
   closes below the SMA; trigger = HyperWave crosses and closes below 20. Enter
   at close, stop below the last swing low, exit when HyperWave crosses above
   80. Mirror for shorts. Adviser's extra rule: at most 3–5 trades in the same
   direction.
3. **BTC 15m FVG strategy** — a Vela/Quant demo: the strategy was described out
   loud and Quant built it on the chart. The video does not publish the full
   specification, only the claim that it is a 15-minute FVG system.
4. **"15 Min Scalping Strategy (Complete Lux Algo Guide)"** (2020) — a
   third-party guide to the old LuxAlgo indicator settings, not an official
   product.

None of these is an official LuxAlgo "algorithm", and none of the paid engines
can be reproduced exactly, because their internals (Smart Trail, strong-signal
classifier, HyperWave) are not published.

## 2. What was ported here

`src/bot/strategies/luxalgo.py` adds eight strategies. Six are bar-for-bar ports
of public Pine source; two are explicitly labelled proxies.

| Strategy | Source | Licence / availability | Fidelity |
| --- | --- | --- | --- |
| `lux_orb` | Opening Range with Breakouts & Targets | CC BY-NC-SA 4.0, full source | Opening-range levels and re-arm logic ported; exits are the conventional ORB reading |
| `lux_fib_0930` | 9:30 AM 15m Fib Breakout | full source | 09:30–09:45 ET opening candle, ATR filter, Fibonacci stop/target, flat at midday |
| `lux_fvg_cisd` | FVG + Liquidity Sweep + CISD | MPL-2.0, full source | State machine ported with the script's defaults (0.5 ATR gap threshold, 20-bar lookback/life) |
| `lux_mss_sweep` | MSS Sweeps | MPL-2.0, full source | Internal leg → CHOCH → BOS → protected level → first-touch sweep |
| `lux_liquidity_sweep` | Liquidity Sweeps | CC BY-NC-SA 4.0, full source | "Only Wicks" pivot sweep definition |
| `lux_trendlines_breaks` | Trendlines with Breaks | CC BY-NC-SA 4.0, full source | ATR-slope pivot trendlines and breaks |
| `lux_so_trend_proxy` | Gold 15m playbook (closed S&O) | rules published in a video | **Proxy**: ATR trail ↔ Smart Trail, EMA/RSI ↔ strong signal, green/red candle rule kept |
| `lux_hyperwave_pullback_proxy` | Nasdaq 15m playbook (closed S&O + OSC) | rules published in a video | **Proxy**: stochastic ↔ HyperWave, 40 SMA, pullback and swing-stop rules kept |

The proxies are not reproductions of the paid indicator. They exist to measure
the published *rules* with open components; any result is labelled `proxy` and
should not be read as "LuxAlgo's indicator made X%".

Licence note: the ports are derivative works of the cited scripts. The
CC BY-NC-SA 4.0 sources require attribution and share-alike for redistribution;
the MPL-2.0 sources keep their file-level terms. This repository is research
tooling, not a redistribution of the Library.

## 3. Backtest protocol

* **Data:** 70,080 real BTCUSDT spot 15m bars, 2024-12-04 09:30 UTC to
  2026-12-04 09:15 UTC (the only 15m series synced in this repo).
* **Engine:** the project's deterministic single-position engine; signals fill
  at the **next** bar's open, stops/targets use the bar's high/low, stop-first
  when both are touched, no look-ahead.
* **Costs:** config defaults are 6bp taker fee + 5bp slippage (22bp round trip)
  plus funding on perpetuals. The diagnostic ladder also runs 0bp and
  maker (2bp + 2bp).
* **Grid:** 87 configurations across the eight families, each crossed with the
  default 2 ATR stop / 4 ATR target.
* **In-sample sweep:** `bot backtest ... -o reports/luxalgo_15m_insample.csv`.
* **Out-of-sample:** `bot validate` walk-forward, 1,000 train / 250 test / 250
  step bars, 276 folds; run per family with `--no-robustness --mc-runs 200`
  (the gate's full robustness pass is not meaningful once OOS is this negative).

Causality is enforced by `tests/test_strategies.py` and
`tests/test_luxalgo.py`: recomputing on a truncated frame must reproduce the
overlapping signals exactly. Session-clock strategies are flat on daily bars by
construction and are tested on 15m data instead.

## 4. Results

### 4.1 Cost ladder, best configuration per family (in-sample)

Expectancy is net of the stated costs, in R (1R = the trade's initial stop
distance). "Best" is the highest-expectancy configuration with >= 30 trades.

| Strategy | zero cost | maker (4bp) | taker (22bp) |
| --- | --- | --- | --- |
| `lux_hyperwave_pullback_proxy` | **+0.083R** (66) | -0.249R (137) | -0.725R (140) |
| `lux_trendlines_breaks` | +0.049R (4401) | -0.132R (4459) | -0.454R (4626) |
| `lux_fvg_cisd` | +0.026R (4040) | -0.151R (4128) | -0.464R (4288) |
| `lux_orb` | +0.021R (3930) | -0.150R (1897) | -0.426R (1938) |
| `lux_fib_0930` | +0.012R (342) | -0.168R (342) | -0.475R (342) |
| `lux_mss_sweep` | +0.003R (4241) | -0.178R (4293) | -0.501R (4443) |
| `lux_so_trend_proxy` | +0.002R (5586) | -0.184R (5586) | -0.504R (6106) |
| `lux_liquidity_sweep` | -0.018R (4553) | -0.192R (4638) | -0.506R (4814) |

Full table with parameters: `reports/luxalgo_15m_costs.csv`.

The same sweep on the USDT-FUTURES 15m series (funding included) lands within
0.03R of the spot result — best family -0.40R — so the sign is not a spot-only
or funding artifact (`reports/luxalgo_futures_15m_insample.csv`).

At zero cost, seven of eight families show a small positive gross edge
(+0.002R to +0.083R); one is slightly negative. At maker costs every family is
negative; at taker costs every family loses roughly 0.42–0.72R per trade.
The round trip is 22bp, while the median 2-ATR stop is 0.53% of price, so costs
are ~0.42R per trade. That arithmetic, not signal quality, is the dominant term.

### 4.2 Walk-forward out-of-sample

276 folds, costs at config defaults (6bp + 5bp + funding), 15m BTC spot.
Artifacts: `reports/lux_wf_*_summary.csv` and `_folds.csv`.

| Strategy | trials | OOS trades | win rate | expectancy | PF | maxDD | Deflated Sharpe |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lux_trendlines_breaks` | 2,484 | 4,705 | 27.2% | **-0.497R** | 0.43 | 100% | 0.000 |
| `lux_so_trend_proxy` | 3,312 | 5,455 | 21.5% | -0.516R | 0.32 | 100% | 0.000 |
| `lux_liquidity_sweep` | 1,656 | 5,175 | 31.8% | -0.527R | 0.39 | 100% | 0.000 |
| `lux_fvg_cisd` | 2,484 | 1,772 | 28.8% | -0.534R | 0.42 | 100% | 0.000 |
| `lux_orb` | 7,452 | 3,240 | 30.6% | -0.541R | 0.35 | 100% | 0.000 |
| `lux_mss_sweep` | 2,484 | 557 | 31.2% | -0.568R | 0.42 | 96% | 0.000 |
| `lux_hyperwave_pullback_proxy` | 1,656 | 5 | 20.0% | -0.758R | 0.04 | 4% | 0.000 |
| `lux_fib_0930` | 2,484 | 14 | 7.1% | -0.923R | 0.04 | 13% | 0.000 |

The last two rows have too few OOS trades to be statistically meaningful; they
are reported for completeness, not as evidence. Every family with a usable
sample is deeply negative, profitable in **0 of 3 regimes**, and would be
refused by the gate on every criterion.

### 4.3 Agreement with the earlier, lower-fidelity study

`tests/test_15m_search.py` already pins a previous set of LuxAlgo-family
approximations (Supertrend, AI-swing core, SMC BOS, FVG, order blocks, sweep,
volume-profile POC): 102 configs, zero profitable at taker costs, OOS
-0.303R to -0.348R, zero-cost gross -0.079R to +0.020R. The source-faithful
ports here land in the same place with a different, more literal rule set. Two
independent implementations agreeing on the sign is the useful part.

## 5. What this means

* **The public 15m playbooks are not an edge on BTC spot at retail costs.**
  Their gross edge, where it exists at all, is a few hundredths of an R; the
  round trip is ~0.42R. No parameter choice in the 87-config sweep closes a gap
  that size.
* **This is consistent with the project's D26 finding** for 15m generally
  (`docs/decisions.md`): 0 of 78 classic configs profitable at real costs,
  best -0.311R. The LuxAlgo families are additional evidence, not an exception.
* **"Chart annotation" is a fair description of several families.** MSS, FVG,
  liquidity sweeps and order blocks identify structure correctly; identifying
  structure is not the same as predicting the next move. At zero cost their
  expectancy rounds to zero.
* **The paid engines remain untested.** Signals & Overlays, PAC, Oscillator
  Matrix and their backtesters are closed and run inside Vela/Quant. A proxy can
  test the *published rules*, not the proprietary signal engine, so no claim is
  made about what the paid indicator would have returned. Anyone can run its
  built-in backtester in Vela on the last 2,000 bars (about 21 days of 15m
  data), which is far too short for this project's standards.
* **The structural caveat in the engine:** a strategy that keeps a desired
  position after a stop is re-entered at the next open unless it flips flat
  (`cooldown_bars` can forbid this; the default is 0, matching every other
  family in the repo). That is why trade counts are in the thousands. A
  pulse-only variant (one trade per signal) was also measured; it is worse, not
  better, because the same cost is paid on a smaller set of trades. The sign of
  the result does not depend on this choice.

## 6. Reproduce

```bash
# In-sample sweep, all eight families, full table
python -m bot.cli backtest -s BTCUSDT -m SPOT -t 15m \
  --strategy lux_orb --strategy lux_fib_0930 --strategy lux_fvg_cisd \
  --strategy lux_mss_sweep --strategy lux_liquidity_sweep \
  --strategy lux_trendlines_breaks --strategy lux_so_trend_proxy \
  --strategy lux_hyperwave_pullback_proxy \
  -o reports/luxalgo_15m_insample.csv

# Cost ladder (zero / maker / taker), best config per family
python scripts/lux_cost_ladder.py        # zero / maker / taker, best per family

# Walk-forward, one family at a time
python -m bot.cli validate -s BTCUSDT -m SPOT -t 15m \
  --strategy lux_trendlines_breaks --no-robustness --mc-runs 200

# Contract tests
python -m pytest tests/test_luxalgo.py tests/test_strategies.py -q
```

Porting notes and the full public Pine sources used are listed in the module
docstring and in the table above. The Library is browsable at
`luxalgo.com/library/` (851 indicators catalogued, 16 populated families); the MCP server
at `mcp.luxalgo.com/mcp` exposes the same catalogue plus Edge Stats and
prop-firm tools.

## 7. Sources

* LuxAlgo product map and open-source page: <https://www.luxalgo.com/oss/>
* Library: <https://www.luxalgo.com/library/> · licence:
  <https://www.luxalgo.com/library/license/>
* GitHub organisation: <https://github.com/LuxAlgo>
* Signals & Overlays, Price Action Concepts, Oscillator Matrix, Backtester
  (S&O/PAC/OSC) library pages (`luxalgo.com/library/indicator/...`)
* Gold 15m playbook video (`youtube.com/watch?v=yNUOMlNHKl8`) and Nasdaq 15m
  playbook video (`youtube.com/watch?v=72NDUrb9JrE`); BTC 15m FVG/Quant demo
  (`youtube.com/watch?v=XSFi_XwE-VI`)
* Public Pine sources ported: `opening-range-with-breakouts-targets`,
  `9-30-am-15m-fib-breakout`, `fvg-liquidity-sweep-cisd`, `mss-sweeps`,
  `liquidity-sweeps`, `trendlines-with-breaks`
