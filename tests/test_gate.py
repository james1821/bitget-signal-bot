"""Gate logic and registry persistence.

The gate tests are mostly about what it *refuses*. A permissive gate with correct
arithmetic would still be useless, so each rejection path is asserted explicitly,
including the subtle ones (degenerate reward/risk, grid-edge robustness, a
regime where the strategy historically loses).
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from bot.gate.gate import GateThresholds, Verdict, evaluate_gate
from bot.gate.registry import Registry, fingerprint
from bot.validation.montecarlo import MonteCarloReport
from bot.validation.pipeline import ValidationReport
from bot.validation.regimes import BEAR, BULL, SIDEWAYS, RegimeReport, RegimeStats
from bot.validation.robustness import RobustnessReport
from bot.validation.stats import Interval
from bot.validation.walkforward import OOSResult


def _regimes(positive: int = 2, current: str = BULL) -> RegimeReport:
    stats = {
        BULL: RegimeStats(
            regime=BULL, trades=30, win_rate=0.7, expectancy_r=0.4, profit_factor=2.0
        ),
        BEAR: RegimeStats(
            regime=BEAR, trades=30, win_rate=0.3, expectancy_r=-0.2, profit_factor=0.6
        ),
        SIDEWAYS: RegimeStats(
            regime=SIDEWAYS, trades=30, win_rate=0.6, expectancy_r=0.1, profit_factor=1.4
        ),
    }
    return RegimeReport(stats=stats, current_regime=current, positive_regimes=positive)


def _mc(p95_dd: float = 10.0) -> MonteCarloReport:
    return MonteCarloReport(
        runs=1000, trades=120, median_max_dd_pct=5.0, p95_max_dd_pct=p95_dd, worst_max_dd_pct=p95_dd
    )


def _robust(passed: bool = True, neighbours: int = 8, positive: int = 6) -> RobustnessReport:
    return RobustnessReport(
        neighbours=neighbours,
        positive=positive,
        median_expectancy_r=0.1 if passed else -0.1,
        passing_fraction=positive / neighbours,
        passed=passed,
    )


def _report(
    *,
    trades: int = 200,
    win_rate: float = 0.75,
    wilson_lower: float = 0.72,
    wilson_upper: float = 0.78,
    expectancy: float = 0.25,
    pf: float = 1.8,
    pf_lower: float = 1.5,
    max_dd: float = 8.0,
    dsr: float = 0.99,
    trials: int = 50,
    regimes: RegimeReport | None = None,
    mc: MonteCarloReport | None = None,
    robustness: RobustnessReport | None = None,
    include_trades: bool = True,
) -> ValidationReport:
    trades_df = pd.DataFrame()
    if include_trades and trades:
        r = np.where(np.arange(trades) % 4 == 0, -1.0, 0.5)
        trades_df = pd.DataFrame(
            {
                "r_multiple": r,
                "entry_price": np.full(trades, 100.0),
                "stop_price": np.full(trades, 98.0),
                "target_price": np.full(trades, 104.0),
                "entry_ts": np.arange(trades),
                "exit_ts": np.arange(trades) + 1,
            }
        )
    oos = OOSResult(trades=trades_df, trials=trials)
    return ValidationReport(
        market="SPOT",
        symbol="BTCUSDT",
        interval="1D",
        strategies=["ema_cross"],
        bars=3000,
        oos=oos,
        metrics={
            "trades": float(trades),
            "win_rate": win_rate,
            "expectancy_r": expectancy,
            "profit_factor": pf,
            "max_dd_pct": max_dd,
            "total_return_pct": 12.0,
            "avg_win_r": 1.0,
            "avg_loss_r": -1.0,
        },
        win_rate_ci=Interval(win_rate, wilson_lower, wilson_upper, trades, 0.95),
        profit_factor_ci=Interval(pf, pf_lower, pf * 1.2, trades, 0.95),
        mc=mc or _mc(),
        regimes=regimes or _regimes(),
        robustness=robustness if robustness is not None else _robust(),
        dsr=dsr,
    )


TH = GateThresholds()


# --------------------------------------------------------------- approval


def test_a_fully_passing_report_is_approved() -> None:
    decision = evaluate_gate(_report(), TH, history_days=3000)
    assert decision.verdict is Verdict.PASS, decision.reason_summary()
    assert decision.approved is True
    assert not decision.failures


def test_approval_requires_every_criterion() -> None:
    """There is exactly one path to approval: all criteria pass."""
    decision = evaluate_gate(_report(), TH, history_days=3000)
    assert len(decision.criteria) >= 8
    assert all(c.passed for c in decision.criteria)


# --------------------------------------------------------------- refusals


def test_too_few_trades_is_rejected() -> None:
    decision = evaluate_gate(_report(trades=40), TH, history_days=3000)
    assert decision.verdict is Verdict.FAIL
    failed = {c.name for c in decision.failures}
    assert "os_trades" in failed


def test_win_rate_judged_on_lower_bound_not_point_estimate() -> None:
    """The LOWER bound is judged, never the point estimate.

    _report() defaults to avg_win=1.0, avg_loss=-1.0, so breakeven is 0.50 and
    the required lower bound is 0.50 + 0.05 margin = 0.55. A 0.54 lower bound
    under a 74% point estimate must therefore FAIL.
    """
    decision = evaluate_gate(_report(win_rate=0.74, wilson_lower=0.54), TH, history_days=3000)
    failed = {c.name for c in decision.failures}
    assert "win_rate_wilson_lower" in failed
    criterion = next(c for c in decision.criteria if c.name == "win_rate_wilson_lower")
    assert criterion.observed == pytest.approx(0.54)


def test_absolute_mode_restores_the_historic_070_test() -> None:
    """win_rate_mode='absolute' is the pre-Phase-D behaviour, exactly:
    74% observed with a 0.66 lower bound fails the 0.70 gate."""
    absolute = GateThresholds(win_rate_mode="absolute")
    decision = evaluate_gate(_report(win_rate=0.74, wilson_lower=0.66), absolute, history_days=3000)
    assert "win_rate_wilson_lower" in {c.name for c in decision.failures}
    criterion = next(c for c in decision.criteria if c.name == "win_rate_wilson_lower")
    assert criterion.observed == pytest.approx(0.66)

    passing = evaluate_gate(_report(win_rate=0.75, wilson_lower=0.72), absolute, history_days=3000)
    assert "win_rate_wilson_lower" not in {c.name for c in passing.failures}


def test_trend_profile_passes_breakeven_relative_win_test() -> None:
    """A 2R trend profile: 36% wins, Wilson lower 0.31, avg win +2.0R,
    avg loss -1.0R -> breakeven 0.333, required 0.383... lower 0.31 fails by
    margin, but with lower 0.40 it passes -- the case the absolute 0.70 test
    made impossible. Expectancy/PF/DSR still gate it separately."""
    report = _report(win_rate=0.36, wilson_lower=0.40, wilson_upper=0.44, expectancy=0.08)
    report.metrics["avg_win_r"] = 2.0
    report.metrics["avg_loss_r"] = -1.0
    decision = evaluate_gate(report, TH, history_days=3000)
    assert "win_rate_wilson_lower" not in {c.name for c in decision.failures}


def test_degenerate_high_win_rate_still_fails_breakeven_test() -> None:
    """0.2R reversion profile: 80% wins but avg win 0.2 / avg loss -1.0 ->
    breakeven 0.833, required 0.883. A 0.74 lower bound fails -- correctly."""
    report = _report(win_rate=0.80, wilson_lower=0.74, wilson_upper=0.85, expectancy=0.05)
    report.metrics["avg_win_r"] = 0.2
    report.metrics["avg_loss_r"] = -1.0
    decision = evaluate_gate(report, TH, history_days=3000)
    assert "win_rate_wilson_lower" in {c.name for c in decision.failures}
    criterion = next(c for c in decision.criteria if c.name == "win_rate_wilson_lower")
    assert "breakeven" in str(criterion.required)


def test_invalid_win_rate_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        GateThresholds(win_rate_mode="lenient")
    with pytest.raises(ValueError):
        GateThresholds(win_rate_margin=1.5)
    with pytest.raises(ValueError):
        GateThresholds(min_wilson_absolute_floor=-0.1)


def test_negative_expectancy_is_rejected() -> None:
    decision = evaluate_gate(_report(expectancy=-0.01), TH, history_days=3000)
    assert "expectancy_after_costs" in {c.name for c in decision.failures}


def test_low_profit_factor_is_rejected() -> None:
    decision = evaluate_gate(_report(pf=1.2, pf_lower=1.05), TH, history_days=3000)
    assert "profit_factor_lower" in {c.name for c in decision.failures}


def test_lucky_point_profit_factor_with_wide_ci_is_rejected() -> None:
    """PF 1.9 with a bootstrap lower bound of 0.9 is not evidence of PF >= 1.3."""
    decision = evaluate_gate(_report(pf=1.9, pf_lower=0.9), TH, history_days=3000)
    assert "profit_factor_lower" in {c.name for c in decision.failures}


def test_degenerate_reward_risk_is_rejected_even_with_high_win_rate() -> None:
    """Tiny TP / huge SL: 80% wins but a reward/risk of 0.2 must be refused."""
    report = _report(win_rate=0.8, wilson_lower=0.74, expectancy=0.05)
    # Override the trade frame's stops/targets: 4 wide stop, 0.8 tight target.
    report.oos.trades = pd.DataFrame(
        {
            "r_multiple": np.where(np.arange(200) % 5 == 0, -1.0, 0.2),
            "entry_price": np.full(200, 100.0),
            "stop_price": np.full(200, 96.0),
            "target_price": np.full(200, 100.8),
            "entry_ts": np.arange(200),
            "exit_ts": np.arange(200) + 1,
        }
    )
    decision = evaluate_gate(report, TH, history_days=3000)
    rr = next(c for c in decision.criteria if c.name == "reward_risk")
    assert rr.passed is False
    assert rr.observed == pytest.approx(0.2)


def test_excessive_realised_drawdown_is_rejected() -> None:
    decision = evaluate_gate(_report(max_dd=40.0), TH, history_days=3000)
    assert "max_drawdown_realised" in {c.name for c in decision.failures}


def test_excessive_monte_carlo_tail_drawdown_is_rejected() -> None:
    decision = evaluate_gate(_report(mc=_mc(p95_dd=45.0)), TH, history_days=3000)
    assert "max_drawdown_monte_carlo_p95" in {c.name for c in decision.failures}


def test_too_few_positive_regimes_is_rejected() -> None:
    decision = evaluate_gate(_report(regimes=_regimes(positive=1)), TH, history_days=3000)
    assert "regimes_positive" in {c.name for c in decision.failures}


def test_current_regime_that_loses_is_rejected() -> None:
    """Today is bear and the strategy loses in bear: no alert."""
    decision = evaluate_gate(_report(regimes=_regimes(current=BEAR)), TH, history_days=3000)
    assert "current_regime_works" in {c.name for c in decision.failures}


def test_failed_robustness_is_rejected() -> None:
    decision = evaluate_gate(_report(robustness=_robust(passed=False)), TH, history_days=3000)
    assert "parameter_robustness" in {c.name for c in decision.failures}


def test_grid_edge_robustness_is_rejected() -> None:
    """1/1 neighbours profitable is unverified, not robust."""
    edge = RobustnessReport(
        neighbours=1, positive=1, passing_fraction=1.0, median_expectancy_r=0.2, passed=False
    )
    decision = evaluate_gate(_report(robustness=edge), TH, history_days=3000)
    assert "parameter_robustness" in {c.name for c in decision.failures}


def test_low_deflated_sharpe_is_rejected() -> None:
    decision = evaluate_gate(_report(dsr=0.4, trials=632), TH, history_days=3000)
    failed = {c.name for c in decision.failures}
    assert "deflated_sharpe" in failed


def test_missing_robustness_report_fails_when_required() -> None:
    report = _report()
    report.robustness = None
    decision = evaluate_gate(report, TH, history_days=3000)
    assert "parameter_robustness" in {c.name for c in decision.failures}


# ------------------------------------------------------- low confidence


def test_thin_history_is_low_confidence_not_a_plain_failure() -> None:
    decision = evaluate_gate(_report(), TH, history_days=45)
    assert decision.verdict is Verdict.LOW_CONFIDENCE
    assert any("LOW CONFIDENCE" in n for n in decision.notes)
    assert "history_days" in {c.name for c in decision.failures}


def test_zero_trades_is_explained_rather_than_blamed_on_the_strategy() -> None:
    decision = evaluate_gate(_report(trades=0), TH, history_days=3000)
    assert decision.verdict is Verdict.FAIL
    assert any("data or window problem" in n for n in decision.notes)


def test_reason_summary_lists_the_failures() -> None:
    decision = evaluate_gate(_report(trades=10, expectancy=-0.5), TH, history_days=3000)
    summary = decision.reason_summary()
    assert "os_trades" in summary
    assert "expectancy_after_costs" in summary


# ------------------------------------------------------------ thresholds


def test_invalid_thresholds_are_rejected() -> None:
    with pytest.raises(ValueError):
        GateThresholds(min_os_trades=-1)
    with pytest.raises(ValueError):
        GateThresholds(max_drawdown_pct=0.0)
    with pytest.raises(ValueError):
        GateThresholds(min_wilson_lower=1.5)


def test_relaxing_thresholds_can_approve_a_marginal_report() -> None:
    """Documents that loosening is possible but must be explicit in config."""
    lenient = GateThresholds(
        min_os_trades=100,
        min_wilson_lower=0.60,
        win_rate_mode="absolute",
        min_profit_factor=1.0,
        min_deflated_sharpe=0.5,
        require_parameter_robustness=False,
    )
    strict_decision = evaluate_gate(_report(dsr=0.6), TH, history_days=3000)
    lenient_decision = evaluate_gate(_report(dsr=0.6), lenient, history_days=3000)
    assert strict_decision.verdict is Verdict.FAIL
    assert lenient_decision.verdict is Verdict.PASS


# --------------------------------------------------------------- registry


def test_registry_stores_an_approved_strategy(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    report = _report()
    decision = evaluate_gate(report, TH, history_days=3000)
    row = registry.register(
        report,
        decision,
        strategy="ema_cross",
        params={"fast": 12, "slow": 55},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
    )
    assert row.status == "approved"
    assert row.is_live
    live = registry.live_strategies()
    assert len(live) == 1
    assert live[0].symbol == "BTCUSDT"


def test_rejected_strategy_is_recorded_but_not_live(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    report = _report(trades=10)
    decision = evaluate_gate(report, TH, history_days=3000)
    row = registry.register(
        report,
        decision,
        strategy="ema_cross",
        params={"fast": 12},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
    )
    assert row.status == "fail"
    assert not row.is_live
    assert registry.live_strategies() == []
    # Still auditable.
    assert registry.counts_by_status().get("fail") == 1


def test_registry_upserts_on_the_same_fingerprint(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    decision = evaluate_gate(_report(), TH, history_days=3000)
    kwargs = dict(
        strategy="ema_cross",
        params={"fast": 12, "slow": 55},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
    )
    registry.register(_report(), decision, **kwargs)
    registry.register(_report(trades=210), decision, **kwargs)
    assert len(registry.all_strategies()) == 1
    assert registry.all_strategies()[0].os_trades == 210


def test_expiry_makes_a_strategy_not_live(tmp_path) -> None:
    """A stale strategy must stop alerting without anyone disabling it by hand."""
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    decision = evaluate_gate(_report(), TH, history_days=3000)
    registry.register(
        _report(),
        decision,
        strategy="ema_cross",
        params={"fast": 12},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
        validity=timedelta(seconds=-1),
    )
    assert registry.expire_stale() == 1
    assert registry.live_strategies() == []
    assert registry.counts_by_status().get("expired") == 1


def test_disable_prevents_alerting(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    decision = evaluate_gate(_report(), TH, history_days=3000)
    row = registry.register(
        _report(),
        decision,
        strategy="ema_cross",
        params={"fast": 12},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
    )
    assert registry.disable(row.fingerprint, "live drift") is True
    assert registry.live_strategies() == []


def test_signal_dedupe_rejects_a_repeat(tmp_path) -> None:
    registry = Registry(url=f"sqlite:///{tmp_path / 'reg.sqlite'}")
    decision = evaluate_gate(_report(), TH, history_days=3000)
    row = registry.register(
        _report(),
        decision,
        strategy="ema_cross",
        params={"fast": 12},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
    )
    kwargs = dict(
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        side="long",
        candle_ts=1_700_000_000_000,
        entry_price=100.0,
        stop_price=98.0,
        target_price=104.0,
        dry_run=True,
        delivered=False,
    )
    first = registry.record_signal(row.id, dedupe_key="k1", **kwargs)
    second = registry.record_signal(row.id, dedupe_key="k1", **kwargs)
    assert first is not None
    assert second is None


def test_fingerprint_is_stable_regardless_of_param_order() -> None:
    a = fingerprint("SPOT", "BTCUSDT", "1D", "ema_cross", {"fast": 12, "slow": 55})
    b = fingerprint("SPOT", "BTCUSDT", "1D", "ema_cross", {"slow": 55, "fast": 12})
    assert a == b


def test_registry_survives_reopening(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'reg.sqlite'}"
    first = Registry(url=url)
    decision = evaluate_gate(_report(), TH, history_days=3000)
    first.register(
        _report(),
        decision,
        strategy="ema_cross",
        params={"fast": 12},
        stop_atr=2.0,
        take_profit_atr=4.0,
        max_holding_bars=48,
        atr_n=14,
        history_days=3000,
    )
    second = Registry(url=url)
    assert len(second.live_strategies()) == 1
