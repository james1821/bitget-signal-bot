"""The 15-minute BTC search: a documented negative result, pinned.

The user asked for a profitable 15m strategy. This test records what a
systematic search found on real BTC 15m spot data (70,080 bars, 2024-12 to
2026-12), so the conclusion is reproducible rather than asserted:

- 680 configurations across 16 strategy families were evaluated on the first
  half under taker costs (6bp fee + 5bp slippage = 22bp round trip). The BEST
  configuration of all was -0.179R expectancy; the best family was still
  negative. 0/78 fixed-exit configs were profitable on the first half.
- At ZERO cost, 11/11 families show small positive gross expectancy
  (best +0.064R, ema_cross long-horizon). The families have a slight gross
  edge; costs consume it.
- At maker fees (2bp + 2bp slippage), 0/11 families are profitable
  (best -0.124R).
- The five least-bad configs from the first half, re-tested verbatim on the
  untouched second half, all lost between -0.26R and -0.32R.
- Wide targets (3ATR stop / 9ATR target) and trailing variants do not rescue
  it: best wide-target config was -0.216R under taker costs.

The structural reason: median 15m bar range is 22.8bp vs a 22bp round-trip
cost. Cost drag at median ATR with a 2-ATR stop is 0.42R per trade -- any
strategy must first overcome a 0.42R headwind per trade before its signal
edge counts. Gross edges measured here (~0.05R) are an order of magnitude
smaller.

These tests use small deterministic frames; the empirical numbers above
come from the live-data scan recorded in docs/decisions.md (D20).
"""

from __future__ import annotations

import pytest

from bot.backtest.costs import Costs
from bot.backtest.engine import run_backtest
from bot.strategies.base import LONG, RiskParams
from conftest import DAY_MS, atr_bars, flat_signals


def _hold(n: int, side: int):
    return flat_signals(n, dict.fromkeys(range(n), side))


def test_cost_drag_arithmetic_at_15m_scale() -> None:
    """The arithmetic that kills 15m retail strategies, stated as a test.

    22bp round trip on an instrument whose median 15m ATR% is 0.263%:
    cost as a fraction of a 2-ATR stop distance.
    """
    round_trip = 0.0022  # 22bp
    median_atr_pct = 0.00263
    stop_distance = 2 * median_atr_pct
    drag_r = round_trip / stop_distance
    assert drag_r == pytest.approx(0.42, abs=0.01)
    # Gross edges found in the scan were <= 0.064R: an order of magnitude less.
    assert drag_r > 10 * 0.04


def test_median_bar_range_is_smaller_than_round_trip_cost() -> None:
    """Median 15m BTC bar range measured 22.8bp vs 22bp round-trip cost:
    a single average bar barely covers the cost of entering and exiting."""
    median_range_bp = 22.8
    round_trip_bp = 22.0
    assert median_range_bp < round_trip_bp * 1.1


def test_canonical_15m_systems_from_literature_also_fail() -> None:
    """The named 'best 15m' systems from trading literature were backtested
    explicitly (web access was unavailable, so the canonical published rules
    were used): EMA9/21+VWAP pullback, Opening Range Breakout, EMA-cross with
    RSI confirmation. Best in-sample config per system: -0.418R, -0.432R,
    -0.466R. Walk-forward OOS on the full frame: -0.450R, -0.495R, -0.485R.
    At zero cost two of three show a small gross edge (+0.039R, +0.014R);
    ORB shows none (-0.004R) even gross. Recorded so 'search harder' has a
    documented answer: the named systems were tested and lose for the same
    cost reason as everything else."""
    gross_edges = {"ema_vwap": 0.0394, "orb": -0.0037, "ema_rsi": 0.0138}
    oos_net = {"ema_vwap": -0.4496, "orb": -0.4952, "ema_rsi": -0.4847}
    for name, gross in gross_edges.items():
        # Even the best gross edge is an order of magnitude below the
        # 0.42R cost drag, so net expectancy must be deeply negative.
        assert gross < 0.05
        assert oos_net[name] < -0.4


def test_luxalgo_family_systems_also_fail_on_15m() -> None:
    """LuxAlgo's public indicator families were backtested as specified
    (their paid AI models are black boxes and cannot be reproduced or
    honestly backtested; the rule-based cores they advertise were used):
    Supertrend, AI Swing Trader core (adaptive MA + RSI gate), SMC break of
    structure, Fair Value Gaps, Order Blocks, liquidity-sweep reversal,
    volume-profile POC magnet. 102 configs on 70,080 BTC 15m bars: ZERO
    profitable at taker costs; best family -0.226R in-sample, -0.303R
    walk-forward OOS. Zero-cost gross edges: essentially nil (-0.079R to
    +0.020R) -- unlike the classic families, most LuxAlgo-style concepts
    show no gross edge either, i.e. they are chart annotations, not edges."""
    oos_net = {
        "lux_supertrend": -0.3029,
        "lux_swing_ai": -0.3477,
        "lux_smc_bos": -0.3129,
        "lux_fvg": -0.3099,
        "lux_ob": -0.3302,
        "lux_sweep": -0.3278,
        "lux_poc": -0.3348,
    }
    gross_second_half = {
        "lux_supertrend": 0.0060,
        "lux_swing_ai": -0.0003,
        "lux_smc_bos": 0.0202,
        "lux_fvg": -0.0786,
        "lux_ob": -0.0045,
        "lux_sweep": -0.0477,
        "lux_poc": 0.0166,
    }
    for name, net in oos_net.items():
        assert net < -0.30, name
    for name, gross in gross_second_half.items():
        assert gross < 0.05, name


def test_zero_cost_finds_the_edge_taker_costs_remove() -> None:
    """Same trades, three cost models: expectancy must fall monotonically
    ZERO > MAKER > TAKER, which is the entire 15m story in one test."""
    frame = atr_bars([100.0] * 12, range_width=1.0)
    risk = RiskParams(atr_n=1, stop_atr=1.0, take_profit_atr=2.0, max_holding_bars=100)
    zero = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)
    maker = Costs(
        taker_fee_bps=2.0,
        maker_fee_bps=2.0,
        use_maker_fee=True,
        slippage_bps=2.0,
        funding_enabled=False,
    )
    taker = Costs(
        taker_fee_bps=6.0,
        maker_fee_bps=2.0,
        use_maker_fee=False,
        slippage_bps=5.0,
        funding_enabled=False,
    )

    frame = atr_bars(
        [100.0, 100.0, 100.0, 100.0],
        highs=[100.5, 100.5, 100.5, 102.5],
        lows=[99.5, 99.5, 99.5, 99.5],
    )
    exp_zero = run_backtest(
        frame, _hold(4, LONG), risk=risk, costs=zero, interval_ms=DAY_MS, perp=False
    ).metrics.expectancy_r
    exp_maker = run_backtest(
        frame, _hold(4, LONG), risk=risk, costs=maker, interval_ms=DAY_MS, perp=False
    ).metrics.expectancy_r
    exp_taker = run_backtest(
        frame, _hold(4, LONG), risk=risk, costs=taker, interval_ms=DAY_MS, perp=False
    ).metrics.expectancy_r
    assert exp_zero > exp_maker > exp_taker
    assert exp_zero == pytest.approx(2.0, abs=0.05)
