"""The statistical signal gate.

A setup is alert-eligible only when **every** criterion passes. The gate is
deliberately incapable of "partial" approval: there is no scoring, no weighting,
and no way to trade a failing condition off against a passing one.

Expect this to approve nothing on most symbols. That is the intended behaviour.
A gate that lets many strategies through is not strict, it is decorative.

Every threshold comes from config, and every decision records *why* each
criterion failed so the output can be audited rather than trusted.

One criterion is worth explaining in detail, because it changed shape:

**Win-rate criterion (breakeven-relative mode, the default).** The historical
test demanded a Wilson lower bound of 0.70 -- a 70% win rate -- regardless of
the strategy's reward/risk. That is mathematically incompatible with trend
following: a system targeting 2R breaks even at a ~33% win rate, so NO trend
strategy could ever pass, however profitable. The criterion now instead asks
the statistically meaningful question: does the Wilson LOWER bound on the win
rate exceed the breakeven win rate implied by the strategy's OWN realised
avg win / avg loss, by a configurable margin? A 2R trend system with a 0.40
lower bound beats its 0.33 breakeven -- genuine evidence of edge. A 0.2R
reversion system with a 0.80 win rate but a 0.83 breakeven still fails, which
is the degenerate case the old test existed to catch. The absolute-floor
parameter (``min_wilson_absolute_floor``) keeps a weak guard against
pathologically low win rates. ``win_rate_mode="absolute"`` restores the
historic 0.70 test exactly. The expectancy, profit-factor-lower-bound and
Deflated Sharpe criteria are unchanged and remain the hard statistical core:
breakeven-relative mode makes the win-rate test *correct*, not *easier* --
a strategy must still clear PF-lower >= 1.30 and DSR >= 0.95.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from bot.validation.montecarlo import MonteCarloReport
from bot.validation.pipeline import ValidationReport
from bot.validation.regimes import RegimeReport


class Verdict(StrEnum):
    """Outcome of a gate evaluation."""

    PASS = "pass"
    FAIL = "fail"
    LOW_CONFIDENCE = "low_confidence"


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """All gate limits. Defaults match config.yaml."""

    min_os_trades: int = 100
    min_wilson_lower: float = 0.70
    # Breakeven-relative win-rate test (default): require the Wilson lower
    # bound to exceed the breakeven win rate implied by the realised
    # avg_win/avg_loss by this margin, and to clear the absolute floor.
    win_rate_mode: str = "breakeven"
    win_rate_margin: float = 0.05
    min_wilson_absolute_floor: float = 0.25
    min_profit_factor: float = 1.30
    min_expectancy_r: float = 0.0
    max_drawdown_pct: float = 25.0
    min_regimes_positive: int = 2
    min_history_days: int = 730
    require_parameter_robustness: bool = True
    min_reward_risk: float = 0.5
    min_deflated_sharpe: float = 0.95
    # A symbol whose history is short must be labelled, not silently approved.
    low_confidence_history_days: int = 730
    # Live trend must not be in a regime where the strategy historically loses.
    require_current_regime_works: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("min_os_trades", self.min_os_trades),
            ("min_history_days", self.min_history_days),
            ("low_confidence_history_days", self.low_confidence_history_days),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        # Proportions in [0, 1].
        for name, value in (
            ("min_wilson_lower", self.min_wilson_lower),
            ("min_deflated_sharpe", self.min_deflated_sharpe),
            ("win_rate_margin", self.win_rate_margin),
            ("min_wilson_absolute_floor", self.min_wilson_absolute_floor),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a proportion in [0, 1]")
        if self.win_rate_mode not in {"breakeven", "absolute"}:
            raise ValueError(
                f"win_rate_mode must be 'breakeven' or 'absolute', got {self.win_rate_mode!r}"
            )
        # Ratios that are unbounded above.
        if self.min_profit_factor < 0.0:
            raise ValueError("min_profit_factor must be non-negative")
        if self.min_reward_risk < 0.0:
            raise ValueError("min_reward_risk must be non-negative")
        if not 0.0 < self.max_drawdown_pct <= 100.0:
            raise ValueError("max_drawdown_pct must be in (0, 100]")


@dataclass(slots=True)
class Criterion:
    name: str
    passed: bool
    observed: Any
    required: Any
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "criterion": self.name,
            "passed": self.passed,
            "observed": self.observed,
            "required": self.required,
            "detail": self.detail,
        }

    def describe(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        observed = self.observed
        if isinstance(observed, float):
            observed = f"{observed:.4g}"
        return f"[{mark}] {self.name}: {observed} (needs {self.required})"


@dataclass(slots=True)
class GateDecision:
    verdict: Verdict
    criteria: list[Criterion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.verdict is Verdict.PASS

    @property
    def failures(self) -> list[Criterion]:
        return [c for c in self.criteria if not c.passed]

    def as_rows(self) -> list[dict[str, Any]]:
        return [c.as_dict() for c in self.criteria]

    def reason_summary(self) -> str:
        if self.approved:
            return "all criteria satisfied"
        failed = [f"{c.name}={c.observed}" for c in self.failures]
        return "; ".join(failed) if failed else "no criteria evaluated"


def _finite(value: float, fallback: float = float("inf")) -> float:
    return float(value) if np.isfinite(value) else fallback


def evaluate_gate(
    report: ValidationReport,
    thresholds: GateThresholds,
    *,
    history_days: float | None = None,
    regimes: RegimeReport | None = None,
    monte_carlo: MonteCarloReport | None = None,
) -> GateDecision:
    """Evaluate every criterion. Approval requires all of them.

    ``history_days`` is the span of *price history* for the symbol, not the OOS
    period. It is separate because the risk here is different: a strategy cannot
    be validated at all on too little data, and the caller should be told that
    explicitly rather than shown a confident-looking failure.
    """
    m = report.metrics
    regime_report = regimes or report.regimes
    mc = monte_carlo or report.mc
    trades = int(m["trades"])
    criteria: list[Criterion] = []
    notes: list[str] = []

    # 1. Enough out-of-sample trades. Below this, every other statistic is noise.
    criteria.append(
        Criterion(
            "os_trades",
            trades >= thresholds.min_os_trades,
            trades,
            f">= {thresholds.min_os_trades}",
            "out-of-sample trades; the rest of the statistics need this to mean anything",
        )
    )

    # 2. Win rate, judged by the Wilson LOWER bound, never the point estimate.
    #    Breakeven-relative (default): the lower bound must beat the breakeven
    #    win rate implied by the strategy's own realised avg win/loss, by the
    #    configured margin, and clear the absolute floor. See module docstring.
    lower = report.win_rate_ci.lower
    if thresholds.win_rate_mode == "absolute":
        win_passed = lower >= thresholds.min_wilson_lower
        win_required = f">= {thresholds.min_wilson_lower:.2f} (absolute)"
        win_detail = f"observed win rate {m['win_rate'] * 100:.1f}% over {trades} trades"
    else:
        avg_win = float(m.get("avg_win_r", 0.0) or 0.0)
        avg_loss = float(m.get("avg_loss_r", 0.0) or 0.0)
        if avg_win > 0 and avg_loss < 0:
            breakeven = abs(avg_loss) / (avg_win + abs(avg_loss))
            required_be = breakeven + thresholds.win_rate_margin
            win_passed = lower >= required_be and lower >= thresholds.min_wilson_absolute_floor
            win_required = (
                f">= breakeven {breakeven:.3f} + {thresholds.win_rate_margin:.2f}"
                f" and >= {thresholds.min_wilson_absolute_floor:.2f} floor"
            )
            win_detail = (
                f"observed win rate {m['win_rate'] * 100:.1f}% over {trades} trades; "
                f"breakeven win rate from realised avg win/loss is {breakeven:.3f}"
            )
        elif avg_win > 0 and avg_loss == 0.0:
            # No losses at all: expectancy carries it; win rate is perfect.
            win_passed = lower >= thresholds.min_wilson_absolute_floor
            win_required = f">= {thresholds.min_wilson_absolute_floor:.2f} floor (no losses)"
            win_detail = f"observed win rate {m['win_rate'] * 100:.1f}% over {trades} trades; no losing trades"
        else:
            win_passed = False
            win_required = "positive avg win and avg loss to derive breakeven"
            win_detail = (
                f"observed win rate {m['win_rate'] * 100:.1f}% over {trades} trades; "
                f"avg_win_r={avg_win:.3f} avg_loss_r={avg_loss:.3f}"
            )
    criteria.append(
        Criterion(
            "win_rate_wilson_lower",
            win_passed,
            round(lower, 4),
            win_required,
            win_detail,
        )
    )

    # 3. Positive expectancy after fees, slippage and funding.
    exp_r = m["expectancy_r"]
    criteria.append(
        Criterion(
            "expectancy_after_costs",
            exp_r > thresholds.min_expectancy_r,
            round(exp_r, 4),
            f"> {thresholds.min_expectancy_r}",
            "net of fees, slippage and funding",
        )
    )

    # 4. Profit factor, using the bootstrap LOWER bound so one lucky trade cannot
    #    carry the result.
    pf_lower = _finite(report.profit_factor_ci.lower, fallback=0.0)
    criteria.append(
        Criterion(
            "profit_factor_lower",
            pf_lower >= thresholds.min_profit_factor,
            round(pf_lower, 3),
            f">= {thresholds.min_profit_factor:.2f}",
            "bootstrap 95% lower bound, not the point estimate",
        )
    )

    # 5. Non-degenerate reward/risk. A tiny target with a huge stop can show a
    #    high win rate while losing money, so the ratio is gated directly.
    rr = float(report.metrics.get("reward_risk", 0.0)) or 0.0
    if rr == 0.0 and report.oos.trades is not None and not report.oos.trades.empty:
        # Derive from realised stops/targets when the engine did not report it.
        stops = (report.oos.trades["entry_price"] - report.oos.trades["stop_price"]).abs()
        targets = (report.oos.trades["target_price"] - report.oos.trades["entry_price"]).abs()
        if stops.mean() > 0:
            rr = float(targets.mean() / stops.mean())
    criteria.append(
        Criterion(
            "reward_risk",
            rr >= thresholds.min_reward_risk,
            round(rr, 3),
            f">= {thresholds.min_reward_risk:.2f}",
            "rejects tiny-TP/huge-SL configs that inflate win rate without edge",
        )
    )

    # 6. Drawdown: the realised path AND the Monte Carlo tail must both be sane.
    dd = float(m["max_dd_pct"])
    criteria.append(
        Criterion(
            "max_drawdown_realised",
            dd <= thresholds.max_drawdown_pct,
            round(dd, 2),
            f"<= {thresholds.max_drawdown_pct}%",
            "realised path at the configured risk per trade",
        )
    )
    mc_dd = float(mc.p95_max_dd_pct) if mc.trades else 0.0
    criteria.append(
        Criterion(
            "max_drawdown_monte_carlo_p95",
            mc_dd <= thresholds.max_drawdown_pct,
            round(mc_dd, 2),
            f"<= {thresholds.max_drawdown_pct}%",
            "95th percentile of resampled orderings",
        )
    )

    # 7. Breadth across regimes, and the *current* regime must be one that works.
    criteria.append(
        Criterion(
            "regimes_positive",
            regime_report.positive_regimes >= thresholds.min_regimes_positive,
            regime_report.positive_regimes,
            f">= {thresholds.min_regimes_positive} of 3",
            "a meaningful sample with positive expectancy counts as positive",
        )
    )
    if thresholds.require_current_regime_works:
        current = regime_report.current_regime
        current_stats = regime_report.stats.get(current)
        current_ok = bool(
            current_stats is not None
            and current_stats.trades > 0
            and current_stats.expectancy_r > 0
        )
        criteria.append(
            Criterion(
                "current_regime_works",
                current_ok,
                current,
                "regime with positive historical expectancy",
                "alerts are refused when today's regime is one where the strategy loses",
            )
        )

    # 8. Parameter robustness.
    if thresholds.require_parameter_robustness:
        robust = bool(report.robustness is not None and report.robustness.passed)
        detail = "not evaluated"
        if report.robustness is not None:
            detail = (
                f"{report.robustness.positive}/{report.robustness.neighbours} neighbours "
                f"profitable, median {report.robustness.median_expectancy_r:+.3f}R"
            )
        criteria.append(Criterion("parameter_robustness", robust, robust, "plateau", detail))

    # 9. Multiple-testing control.
    criteria.append(
        Criterion(
            "deflated_sharpe",
            report.dsr >= thresholds.min_deflated_sharpe,
            round(report.dsr, 4),
            f">= {thresholds.min_deflated_sharpe:.2f}",
            f"probability the result beats selection noise, after {report.oos.trials} trials",
        )
    )

    # 10. Enough history. This one can downgrade to low_confidence rather than a
    #     plain failure, so the caller can distinguish "bad" from "unproven".
    low_confidence = False
    if history_days is not None:
        enough = history_days >= thresholds.min_history_days
        criteria.append(
            Criterion(
                "history_days",
                enough,
                round(history_days, 1),
                f">= {thresholds.min_history_days}",
                "thin history cannot support the walk-forward windows",
            )
        )
        if not enough:
            low_confidence = True
            notes.append(
                f"only {history_days:.0f} days of history: flagged LOW CONFIDENCE. "
                f"Tokenised stocks launched recently often cannot reach the "
                f"{thresholds.min_os_trades}-trade minimum at all."
            )

    if trades == 0:
        notes.append(
            "zero out-of-sample trades: this is a data or window problem, not a "
            "verdict on the strategy"
        )

    failures = [c for c in criteria if not c.passed]
    if not failures:
        verdict = Verdict.PASS
    elif low_confidence:
        verdict = Verdict.LOW_CONFIDENCE
    else:
        verdict = Verdict.FAIL

    return GateDecision(verdict=verdict, criteria=criteria, notes=notes)
