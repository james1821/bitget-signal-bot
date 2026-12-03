"""Monte Carlo analysis of a trade sequence.

Shuffling the order of realised trades keeps the return distribution identical
while changing the equity path. That isolates *sequence risk*: two strategies
with the same expectancy can have wildly different drawdowns depending on
whether the losses arrive early or late.

The output answers two questions the gate cares about:
- How bad can drawdown realistically get, not just the one path that happened?
- What fraction of orderings would have breached the drawdown limit?

Sizing convention
-----------------
Resampling is done on **R-multiples** with a fixed fractional risk per trade
(``risk_per_trade``, default 1% of equity). This matters. Compounding raw price
returns implicitly assumes the whole equity is committed to every trade, which
turns an ordinary 2-ATR stop into an enormous equity hit: it reported >100%
drawdown and a 100% ruin probability for a strategy whose actual path drawdown
was 40%. Fixed-fractional risk is how a signal service would realistically be
followed, and it makes drawdown directly comparable to a gate limit in percent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class MonteCarloReport:
    runs: int = 0
    trades: int = 0
    seed: int = 42
    risk_per_trade: float = 0.01
    median_return_pct: float = 0.0
    p05_return_pct: float = 0.0
    p95_return_pct: float = 0.0
    median_max_dd_pct: float = 0.0
    p95_max_dd_pct: float = 0.0
    worst_max_dd_pct: float = 0.0
    breach_fraction: float = 0.0
    ruin_fraction: float = 0.0
    drawdown_limit_pct: float = 25.0
    ruin_threshold_pct: float = 50.0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "runs": self.runs,
            "trades": self.trades,
            "risk_per_trade_pct": round(100.0 * self.risk_per_trade, 2),
            "median_return_pct": round(self.median_return_pct, 2),
            "p05_return_pct": round(self.p05_return_pct, 2),
            "p95_return_pct": round(self.p95_return_pct, 2),
            "median_max_dd_pct": round(self.median_max_dd_pct, 2),
            "p95_max_dd_pct": round(self.p95_max_dd_pct, 2),
            "worst_max_dd_pct": round(self.worst_max_dd_pct, 2),
            "dd_breach_pct": round(100.0 * self.breach_fraction, 1),
            "ruin_pct": round(100.0 * self.ruin_fraction, 1),
            "drawdown_limit_pct": self.drawdown_limit_pct,
        }


def _path_stats(
    r_multiples: np.ndarray, risk_per_trade: float, start: float = 1.0
) -> tuple[float, float]:
    """Final equity multiple and max drawdown percentage for one trade ordering.

    Each trade risks ``risk_per_trade`` of *current* equity per 1R, so equity
    scales with the R-multiple actually realised. A single trade is clamped to
    -99.9% so a catastrophic outlier marks a loss instead of flipping equity
    negative.
    """
    if r_multiples.size == 0:
        return start, 0.0
    step_returns = np.clip(r_multiples * risk_per_trade, -0.999, None)
    curve = start * np.cumprod(1.0 + step_returns)
    full = np.concatenate([[start], curve])
    running_max = np.maximum.accumulate(full)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (full - running_max) / running_max
    dd = dd[np.isfinite(dd)]
    return float(curve[-1]), float(-dd.min() * 100.0) if dd.size else 0.0


def monte_carlo(
    trade_r_multiples: np.ndarray,
    *,
    runs: int = 1000,
    seed: int = 42,
    risk_per_trade: float = 0.01,
    drawdown_limit_pct: float = 25.0,
    ruin_threshold_pct: float = 50.0,
    resample: bool = True,
) -> MonteCarloReport:
    """Bootstrap (or shuffle) trade order and summarise the equity outcomes.

    ``resample=True`` bootstraps with replacement, which also models uncertainty
    in the return distribution. ``resample=False`` is a pure permutation and
    isolates ordering risk alone.
    """
    report = MonteCarloReport(
        runs=runs,
        drawdown_limit_pct=drawdown_limit_pct,
        ruin_threshold_pct=ruin_threshold_pct,
        seed=seed,
        risk_per_trade=risk_per_trade,
    )
    arr = np.asarray(trade_r_multiples, dtype="float64")
    arr = arr[np.isfinite(arr)]
    report.trades = int(arr.size)
    if arr.size < 5:
        report.notes.append("fewer than 5 trades: Monte Carlo is not meaningful")
        return report

    rng = np.random.default_rng(seed)
    finals = np.empty(runs, dtype="float64")
    drawdowns = np.empty(runs, dtype="float64")

    for i in range(runs):
        sample = rng.choice(arr, size=arr.size, replace=True) if resample else rng.permutation(arr)
        finals[i], drawdowns[i] = _path_stats(sample, risk_per_trade)

    report.median_return_pct = float((np.median(finals) - 1.0) * 100.0)
    report.p05_return_pct = float((np.quantile(finals, 0.05) - 1.0) * 100.0)
    report.p95_return_pct = float((np.quantile(finals, 0.95) - 1.0) * 100.0)
    report.median_max_dd_pct = float(np.median(drawdowns))
    report.p95_max_dd_pct = float(np.quantile(drawdowns, 0.95))
    report.worst_max_dd_pct = float(drawdowns.max())
    report.breach_fraction = float((drawdowns > drawdown_limit_pct).mean())
    # Ruin = losing more than the ruin threshold of starting capital on some path.
    report.ruin_fraction = float((finals < 1.0 - ruin_threshold_pct / 100.0).mean())
    return report
