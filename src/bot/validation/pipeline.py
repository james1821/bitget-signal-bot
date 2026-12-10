"""The full validation pipeline for one symbol/strategy.

Order matters and mirrors how the decision should be made:

1. Walk-forward produces the out-of-sample trade record. Nothing downstream may
   look at in-sample performance to decide anything.
2. Regimes are attached to the OOS trades only.
3. Monte Carlo runs on the OOS trade sequence, since that is the distribution we
   actually have evidence for.
4. Parameter robustness re-runs neighbours on the full history. This is the one
   step that uses more than OOS data, because the question it answers ("is the
   chosen setting a spike?") is about the parameter landscape, not about forward
   performance.
5. Multiple-testing correction uses the true number of trials attempted.

Every threshold comes from config so the gate is auditable.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs
from bot.backtest.data import is_perp
from bot.strategies import all_candidates
from bot.strategies.base import RiskParams
from bot.validation.montecarlo import MonteCarloReport, monte_carlo
from bot.validation.regimes import RegimeReport, attach_regimes, evaluate_regimes
from bot.validation.robustness import RobustnessReport, evaluate_robustness
from bot.validation.stats import (
    Interval,
    deflated_sharpe_ratio,
    profit_factor_lower_bound,
    wilson_interval,
)
from bot.validation.walkforward import (
    OOSResult,
    WalkForwardConfig,
    oos_metrics,
    walk_forward,
)


@dataclass(slots=True)
class ValidationReport:
    market: str
    symbol: str
    interval: str
    strategies: list[str]
    bars: int
    oos: OOSResult
    metrics: dict[str, float]
    win_rate_ci: Interval
    profit_factor_ci: Interval
    mc: MonteCarloReport
    regimes: RegimeReport
    robustness: RobustnessReport | None = None
    dsr: float = 0.0
    per_trade_sharpe: float = 0.0
    notes: list[str] = field(default_factory=list)

    def summary_rows(self) -> list[tuple[str, str]]:
        m = self.metrics
        rows = [
            ("Symbol", f"{self.market}/{self.symbol} {self.interval}"),
            ("Strategies searched", ", ".join(self.strategies)),
            ("Configurations tried (trials)", f"{self.oos.trials}"),
            ("Walk-forward folds", f"{self.oos.fold_count}"),
            ("Bars in series", f"{self.bars}"),
            ("", ""),
            ("OOS trades", f"{int(m['trades'])}"),
            ("OOS win rate", f"{m['win_rate'] * 100:.1f}%"),
            (
                "Win rate 95% Wilson",
                f"{self.win_rate_ci.lower * 100:.1f}% to {self.win_rate_ci.upper * 100:.1f}%",
            ),
            ("Expectancy per trade", f"{m['expectancy_r']:+.4f}R"),
            (
                "Profit factor",
                "inf" if not np.isfinite(m["profit_factor"]) else f"{m['profit_factor']:.2f}",
            ),
            (
                "Profit factor 95% CI",
                "inf"
                if not np.isfinite(self.profit_factor_ci.lower)
                else f"{self.profit_factor_ci.lower:.2f} to "
                f"{'inf' if not np.isfinite(self.profit_factor_ci.upper) else f'{self.profit_factor_ci.upper:.2f}'}",
            ),
            ("Max drawdown (actual path)", f"{m['max_dd_pct']:.1f}%"),
            ("Total return", f"{m['total_return_pct']:+.1f}%"),
            ("", ""),
            ("Monte Carlo median maxDD", f"{self.mc.median_max_dd_pct:.1f}%"),
            ("Monte Carlo 95th pct maxDD", f"{self.mc.p95_max_dd_pct:.1f}%"),
            ("Monte Carlo P(drawdown breach)", f"{self.mc.breach_fraction * 100:.1f}%"),
            ("Monte Carlo P(ruin)", f"{self.mc.ruin_fraction * 100:.1f}%"),
            ("", ""),
            ("Regimes positive (of 3)", f"{self.regimes.positive_regimes}"),
            ("Current regime", self.regimes.current_regime),
            ("", ""),
            ("Per-trade Sharpe", f"{self.per_trade_sharpe:+.4f}"),
            ("Deflated Sharpe (P > selection)", f"{self.dsr:.3f}"),
        ]
        if self.robustness is not None:
            rows.extend(
                [
                    ("", ""),
                    ("Neighbour configs tested", f"{self.robustness.neighbours}"),
                    (
                        "Neighbours profitable",
                        f"{self.robustness.positive}/{self.robustness.neighbours} "
                        f"({self.robustness.passing_fraction * 100:.0f}%)",
                    ),
                    ("Neighbour median expectancy", f"{self.robustness.median_expectancy_r:+.4f}R"),
                    ("Parameter robustness", "PASS" if self.robustness.passed else "FAIL"),
                ]
            )
        return rows

    def as_dict(self) -> dict[str, Any]:
        return {
            "market": self.market,
            "symbol": self.symbol,
            "interval": self.interval,
            "strategies": ",".join(self.strategies),
            "bars": self.bars,
            "trials": self.oos.trials,
            "folds": self.oos.fold_count,
            **{k: v for k, v in self.metrics.items()},
            "win_rate_lower": self.win_rate_ci.lower,
            "win_rate_upper": self.win_rate_ci.upper,
            "pf_lower": self.profit_factor_ci.lower,
            "pf_upper": self.profit_factor_ci.upper,
            "mc_median_dd": self.mc.median_max_dd_pct,
            "mc_p95_dd": self.mc.p95_max_dd_pct,
            "mc_breach": self.mc.breach_fraction,
            "mc_ruin": self.mc.ruin_fraction,
            "regimes_positive": self.regimes.positive_regimes,
            "current_regime": self.regimes.current_regime,
            "dsr": self.dsr,
            "per_trade_sharpe": self.per_trade_sharpe,
            "robust": None if self.robustness is None else self.robustness.passed,
        }


def per_trade_sharpe(r_multiples: np.ndarray) -> float:
    """Sharpe of the trade sequence at trade frequency (NOT annualised).

    This is the correct input for the Deflated Sharpe Ratio. Annualising it here
    would inflate every result and defeat the correction.
    """
    arr = np.asarray(r_multiples, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return 0.0
    sd = float(arr.std(ddof=1))
    if sd <= 0:
        return 0.0
    return float(arr.mean() / sd)


def validate(
    frame: pd.DataFrame,
    *,
    market: str,
    symbol: str,
    interval: str,
    strategy_names: list[str] | None = None,
    costs: Costs,
    wf: WalkForwardConfig,
    monte_carlo_runs: int = 1000,
    seed: int = 42,
    max_drawdown_pct: float = 25.0,
    risk_per_trade: float = 0.01,
    check_robustness: bool = True,
    risk_grid: Iterable[RiskParams] | None = None,
) -> ValidationReport:
    """Run the full pipeline and return an auditable report.

    ``risk_per_trade`` is the fraction of equity risked per 1R. It is required so
    Monte Carlo drawdowns are expressed in realistic portfolio terms instead of
    assuming the entire account is committed to each trade.
    """
    perp = is_perp(market)
    candidates = all_candidates(strategy_names, risk_grid=risk_grid)

    oos = walk_forward(frame, candidates, interval=interval, costs=costs, perp=perp, cfg=wf)
    metrics = oos_metrics(oos, risk_per_trade=risk_per_trade)
    r = oos.expectancy_series()

    wins = int((r > 0).sum())
    trials = max(oos.trials, 1)
    win_ci = wilson_interval(wins, int(r.size))
    pf_ci = profit_factor_lower_bound(r, runs=max(200, monte_carlo_runs // 2), seed=seed)

    mc = monte_carlo(
        r,
        runs=monte_carlo_runs,
        seed=seed,
        risk_per_trade=risk_per_trade,
        drawdown_limit_pct=max_drawdown_pct,
    )

    tagged = attach_regimes(frame, oos.trades) if not oos.is_empty else oos.trades
    regime_report = evaluate_regimes(tagged, frame=frame)

    sr = per_trade_sharpe(r)
    dsr = deflated_sharpe_ratio(sr, trials=trials, n_obs=max(int(r.size), 1))

    notes: list[str] = []
    robustness: RobustnessReport | None = None
    robust_passed = wf.min_train_trades <= int(metrics["trades"])
    chosen_candidates = [f.chosen_candidate for f in oos.folds if f.chosen_candidate]
    if check_robustness and robust_passed and chosen_candidates:
        # Sweep neighbours of the configuration actually chosen in the final fold.
        robustness = evaluate_robustness(
            frame,
            chosen_candidates[-1],
            interval=interval,
            costs=costs,
            perp=perp,
            chosen_expectancy_r=float(metrics["expectancy_r"]),
        )
    else:
        notes.append("parameter robustness not evaluated (insufficient OOS trades or folds)")

    if int(metrics["trades"]) == 0:
        notes.append(
            "no out-of-sample trades were produced; this is a data/window problem, "
            "not evidence of a bad strategy"
        )

    return ValidationReport(
        market=market,
        symbol=symbol,
        interval=interval,
        strategies=sorted({c.strategy.name for c in candidates}),
        bars=len(frame),
        oos=oos,
        metrics=metrics,
        win_rate_ci=win_ci,
        profit_factor_ci=pf_ci,
        mc=mc,
        regimes=regime_report,
        robustness=robustness,
        dsr=dsr,
        per_trade_sharpe=sr,
        notes=notes,
    )
