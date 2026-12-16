"""Running many strategy candidates over one series, cheaply.

Used by `bot backtest` (report a table) and by Phase 3 walk-forward (which
re-runs the same code on train and test windows, so there is exactly one engine
and no train/test behaviour drift).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from bot.backtest.costs import Costs
from bot.backtest.engine import BacktestResult, run_backtest
from bot.data.intervals import interval_ms
from bot.strategies.base import Candidate, RiskParams


@dataclass(slots=True)
class CandidateResult:
    candidate: Candidate
    result: BacktestResult

    @property
    def key(self) -> str:
        return self.candidate.key

    def summary(self) -> dict[str, Any]:
        row = {"strategy": self.candidate.strategy.name}
        row.update({f"p_{k}": v for k, v in self.candidate.strategy.params.items()})
        row.update(self.result.metrics.as_row())
        row["stop_atr"] = self.candidate.risk.stop_atr
        row["tp_atr"] = self.candidate.risk.take_profit_atr
        return row


def warmup_bars(candidate: Candidate) -> int:
    """Bars needed before indicators are meaningful, per strategy.

    Deliberately generous: too much warm-up only loses a few bars, while too
    little lets a strategy trade on NaN-derived levels.
    """
    params = candidate.strategy.params
    needed = candidate.risk.atr_n
    for key in ("slow", "channel", "bb_n", "trend_n", "period", "adx_n", "length"):
        if key in params:
            needed = max(needed, int(params[key]))
    for key in ("sma_n", "osc_n", "ttl_bars", "lookback", "max_age", "trail_n"):
        if key in params:
            needed = max(needed, int(params[key]))
    if candidate.strategy.name == "lux_fib_0930":
        needed = max(needed, int(params.get("atr_n", 14)) + 1)
    if candidate.strategy.name == "lux_mss_sweep":
        # The leg calculation reaches `length` bars back and needs its window.
        needed = max(needed, int(params.get("length", 5)) * 2 + 2)
    if candidate.strategy.name == "lux_liquidity_sweep":
        needed = max(needed, int(params.get("length", 5)) * 2 + 2)
    if candidate.strategy.name == "lux_trendlines_breaks":
        needed = max(needed, int(params.get("length", 14)) * 2 + 2)
    if "n" in params:
        needed = max(needed, int(params["n"]))
    if "mom_n" in params:
        needed = max(needed, int(params["mom_n"]) * 3)
    if "vol_n" in params:
        needed = max(needed, int(params["vol_n"]))
    if "trend_n" in params:
        # Regime labels need the trend window plus the slope lookback before
        # the first non-default label can appear.
        needed = max(needed, int(params["trend_n"]) + int(params.get("slope_n", 20)))
    if candidate.strategy.name == "bollinger":
        needed = max(needed, 50)
    if candidate.strategy.name == "rsi_reversion":
        needed = max(needed, int(params.get("rsi_n", 14)) + 1)
    if candidate.strategy.name == "15_min_trade":
        # EMA 200 cloud plus the BX Trender RSI/T3 warm-up chain.
        needed = max(needed, 200 + 60)
        if candidate.risk.htf_ema_bars > 0:
            needed = max(
                needed,
                int(candidate.risk.htf_ema_bars) + int(candidate.risk.htf_slope_bars),
            )
    if candidate.strategy.name == "Claudes_SupandRes":
        # 1h EMA50/200 bias (~800 15m bars), 1W calendar levels and pivot
        # confirmation windows need enough lead-in before the selected period.
        needed = max(needed, 1500)
    return int(needed) + 5


def run_candidate(
    frame: pd.DataFrame,
    candidate: Candidate,
    *,
    interval: str,
    costs: Costs,
    perp: bool,
    risk: RiskParams | None = None,
) -> CandidateResult:
    """Backtest one candidate on an already-warmed frame."""
    resolved = risk or candidate.risk
    signals = candidate.strategy.generate_signals(frame, risk=resolved)
    result = run_backtest(
        frame,
        signals,
        risk=resolved,
        costs=costs,
        interval_ms=interval_ms(interval),
        perp=perp,
    )
    return CandidateResult(candidate, result)


def run_many(
    frame: pd.DataFrame,
    candidates: list[Candidate],
    *,
    interval: str,
    costs: Costs,
    perp: bool,
) -> list[CandidateResult]:
    """Backtest every candidate. Warm-up is applied per candidate, not globally."""
    out: list[CandidateResult] = []
    for candidate in candidates:
        warm = warmup_bars(candidate)
        trimmed = frame.iloc[warm:].reset_index(drop=True) if len(frame) > warm else frame.iloc[0:0]
        if len(trimmed) < 30:
            continue
        out.append(run_candidate(trimmed, candidate, interval=interval, costs=costs, perp=perp))
    return out


def results_table(results: list[CandidateResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([r.summary() for r in results])
