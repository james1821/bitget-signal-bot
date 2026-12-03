"""Validation: walk-forward, robustness, Monte Carlo and regime splits."""

from bot.validation.montecarlo import MonteCarloReport, monte_carlo
from bot.validation.regimes import RegimeReport, attach_regimes, evaluate_regimes
from bot.validation.robustness import RobustnessReport, evaluate_robustness
from bot.validation.stats import (
    Interval,
    deflated_sharpe_ratio,
    probabilistic_sharpe,
    simple_interval,
    wilson_interval,
)
from bot.validation.walkforward import (
    Fold,
    OOSResult,
    WalkForwardConfig,
    oos_metrics,
    walk_forward,
)

__all__ = [
    "Fold",
    "Interval",
    "MonteCarloReport",
    "OOSResult",
    "RegimeReport",
    "RobustnessReport",
    "WalkForwardConfig",
    "attach_regimes",
    "deflated_sharpe_ratio",
    "evaluate_regimes",
    "evaluate_robustness",
    "monte_carlo",
    "oos_metrics",
    "probabilistic_sharpe",
    "simple_interval",
    "walk_forward",
    "wilson_interval",
]
