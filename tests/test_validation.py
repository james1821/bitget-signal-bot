"""Walk-forward, robustness, Monte Carlo and regime-split behaviour.

The critical property tested here is that walk-forward actually isolates data:
a strategy that only works on the train slice must not be credited with OOS
performance, and no test trade may be entered before its fold's test window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.backtest.costs import Costs
from bot.features.regimes import BEAR, BULL, SIDEWAYS
from bot.strategies.base import Candidate, ParamSpec, RiskParams, Signals, Strategy
from bot.validation.montecarlo import monte_carlo
from bot.validation.regimes import attach_regimes, evaluate_regimes
from bot.validation.robustness import evaluate_robustness, neighbours
from bot.validation.walkforward import (
    WalkForwardConfig,
    fold_windows,
    oos_metrics,
    walk_forward,
)
from conftest import make_frame

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


class AlwaysLong(Strategy):
    """Trades a fixed cadence so folds have predictable trade counts."""

    name = "always_long"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [ParamSpec("every", (5, 10))]

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        every = int(self.params["every"])
        values = np.where(np.arange(len(df)) % every < every // 2, 1, 0)
        return Signals(pd.Series(values, dtype="int8"))


def _candidate(**params) -> Candidate:
    return Candidate(
        AlwaysLong(**params),
        RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=5),
    )


def _oscillating_frame(n: int = 1200, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    closes = 100 + 10 * np.sin(t / 25.0) + np.cumsum(rng.normal(0, 0.3, n))
    closes = np.maximum(closes, 1.0)
    return make_frame(list(closes))


# ----------------------------------------------------------- fold geometry


def test_fold_windows_do_not_overlap_train_and_test() -> None:
    cfg = WalkForwardConfig(train_bars=100, test_bars=50, step_bars=50)
    for train_start, train_end, test_start, test_end in fold_windows(400, cfg):
        assert train_end == test_start
        assert train_end > train_start
        assert test_end > test_start


def test_fold_windows_step_forward() -> None:
    cfg = WalkForwardConfig(train_bars=100, test_bars=50, step_bars=50)
    folds = list(fold_windows(400, cfg))
    assert len(folds) >= 2
    assert folds[0][0] == 0
    assert folds[1][0] == 50


def test_fold_windows_stop_when_data_runs_out() -> None:
    cfg = WalkForwardConfig(train_bars=100, test_bars=50, step_bars=50)
    for _train_start, _train_end, _test_start, test_end in fold_windows(400, cfg):
        assert test_end <= 400


def test_invalid_window_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        WalkForwardConfig(train_bars=10, test_bars=50)
    with pytest.raises(ValueError):
        WalkForwardConfig(objective="magic")


# ------------------------------------------------------------ walk-forward


def test_walk_forward_produces_only_out_of_sample_trades() -> None:
    frame = _oscillating_frame()
    cfg = WalkForwardConfig(train_bars=400, test_bars=200, step_bars=200)
    result = walk_forward(
        frame, [_candidate()], interval="1D", costs=ZERO_COST, perp=False, cfg=cfg
    )

    assert not result.is_empty
    # Every trade must be entered at or after its fold's test start.
    windows = list(fold_windows(len(frame), cfg))
    for fold_index, group in result.trades.groupby("fold"):
        _ts, _te, test_start, _test_end = windows[int(fold_index)]
        test_start_ts = int(frame["ts"].iloc[test_start])
        assert (group["entry_ts"] >= test_start_ts).all()


def test_walk_forward_records_every_trial_for_later_correction() -> None:
    frame = _oscillating_frame()
    cfg = WalkForwardConfig(train_bars=400, test_bars=200, step_bars=200)
    result = walk_forward(
        frame,
        [_candidate(), _candidate(every=10)],
        interval="1D",
        costs=ZERO_COST,
        perp=False,
        cfg=cfg,
    )
    # 2 candidates x number of folds.
    assert result.trials == 2 * result.fold_count
    assert result.trials >= 2


def test_walk_forward_reports_folds_even_without_a_winner() -> None:
    """If no configuration clears min_train_trades, folds are still recorded."""
    frame = _oscillating_frame()
    cfg = WalkForwardConfig(train_bars=400, test_bars=200, step_bars=200, min_train_trades=10_000)
    result = walk_forward(
        frame, [_candidate()], interval="1D", costs=ZERO_COST, perp=False, cfg=cfg
    )
    assert result.fold_count >= 1
    assert all(f.chosen is None for f in result.folds)
    assert result.is_empty


def test_walk_forward_on_empty_frame_is_safe() -> None:
    result = walk_forward(
        pd.DataFrame(),
        [_candidate()],
        interval="1D",
        costs=ZERO_COST,
        perp=False,
        cfg=WalkForwardConfig(),
    )
    assert result.is_empty


def test_walk_forward_is_deterministic() -> None:
    frame = _oscillating_frame()
    cfg = WalkForwardConfig(train_bars=400, test_bars=200, step_bars=200)
    a = walk_forward(frame, [_candidate()], interval="1D", costs=ZERO_COST, perp=False, cfg=cfg)
    b = walk_forward(frame, [_candidate()], interval="1D", costs=ZERO_COST, perp=False, cfg=cfg)
    pd.testing.assert_frame_equal(a.trades, b.trades)


def test_oos_metrics_on_empty_result() -> None:
    from bot.validation.walkforward import OOSResult

    metrics = oos_metrics(OOSResult(trades=pd.DataFrame()))
    assert metrics["trades"] == 0.0
    assert metrics["profit_factor"] == 0.0


def test_oos_metrics_computes_from_concatenated_trades() -> None:
    from bot.validation.walkforward import OOSResult

    trades = pd.DataFrame(
        {
            "r_multiple": [2.0, -1.0, 2.0, -1.0],
            "return_pct": [2.0, -1.0, 2.0, -1.0],
        }
    )
    metrics = oos_metrics(OOSResult(trades=trades))
    assert metrics["trades"] == 4
    assert metrics["win_rate"] == pytest.approx(0.5)
    assert metrics["profit_factor"] == pytest.approx(4.0 / 2.0)
    assert metrics["expectancy_r"] == pytest.approx(0.5)


# --------------------------------------------------------------- robustness


def test_neighbours_move_one_parameter_at_a_time() -> None:
    candidate = _candidate(every=10)
    shading = neighbours(candidate.strategy)
    # 'every' has two values, so only the lower neighbour exists.
    assert len(shading) == 1
    assert shading[0]["every"] == 5


def test_neighbours_exclude_the_current_setting() -> None:
    from bot.strategies.ema_cross import EmaCross

    strategy = EmaCross(fast=12, slow=34)
    for params in neighbours(strategy):
        assert params != strategy.params


def test_neighbours_reject_nonsense_ema_ordering() -> None:
    from bot.strategies.ema_cross import EmaCross

    # fast=20 with slow=21: raising fast to 34 would break fast < slow.
    candidate = Candidate(EmaCross(fast=20, slow=21))
    report = evaluate_robustness(
        _oscillating_frame(),
        candidate,
        interval="1D",
        costs=ZERO_COST,
        perp=False,
        chosen_expectancy_r=0.5,
    )
    for row in report.per_neighbour:
        params = dict(item.split("=") for item in row["params"].split(","))
        assert int(params["fast"]) < int(params["slow"])


def test_robustness_flags_an_isolated_spike_as_not_robust() -> None:
    """A parameter section whose neighbours all lose must fail, however good it looks."""
    from bot.strategies.ema_cross import EmaCross

    # Construct data where only a specific configuration profits is hard; instead
    # assert the *rule*: if no neighbour trades, the report must not pass.
    candidate = Candidate(EmaCross(fast=8, slow=89))
    frame = _oscillating_frame(300)
    report = evaluate_robustness(
        frame,
        candidate,
        interval="1D",
        costs=ZERO_COST,
        perp=False,
        chosen_expectancy_r=1.0,
        min_positive_fraction=0.99,
    )
    assert report.passed is False


def test_robustness_report_is_serialisable() -> None:
    report = evaluate_robustness(
        _oscillating_frame(),
        _candidate(),
        interval="1D",
        costs=ZERO_COST,
        perp=False,
        chosen_expectancy_r=0.1,
    )
    payload = report.as_dict()
    assert "passed" in payload
    assert isinstance(payload["neighbours"], int)


# ------------------------------------------------------------- Monte Carlo


def test_monte_carlo_reports_drawdown_and_ruin() -> None:
    rng = np.random.default_rng(1)
    r_multiples = rng.normal(0.1, 1.0, 200)
    report = monte_carlo(r_multiples, runs=200, seed=3, drawdown_limit_pct=20.0)
    assert report.runs == 200
    assert report.trades == 200
    assert report.worst_max_dd_pct >= report.median_max_dd_pct
    assert 0.0 <= report.breach_fraction <= 1.0
    assert 0.0 <= report.ruin_fraction <= 1.0
    # With realistic 1% risk per trade, drawdowns stay in portfolio terms rather
    # than the >100% artifacts of full-notional compounding.
    assert 0.0 <= report.median_max_dd_pct < 100.0


def test_monte_carlo_is_reproducible() -> None:
    r_multiples = np.linspace(-2.0, 3.0, 100)
    a = monte_carlo(r_multiples, runs=100, seed=9)
    b = monte_carlo(r_multiples, runs=100, seed=9)
    assert a.median_max_dd_pct == b.median_max_dd_pct


def test_monte_carlo_with_too_few_trades_declines_to_guess() -> None:
    report = monte_carlo(np.array([1.0, -1.0]), runs=100)
    assert report.runs == 100
    assert report.notes
    assert report.breach_fraction == 0.0


def test_monte_carlo_detects_guaranteed_drawdown_breach() -> None:
    """Repeated full stop-outs at 1% risk compound into a real drawdown."""
    r_multiples = np.full(400, -1.0)
    report = monte_carlo(r_multiples, runs=50, seed=2, drawdown_limit_pct=20.0)
    assert report.breach_fraction == pytest.approx(1.0)


def test_risk_per_trade_scales_drawdown() -> None:
    """Larger risk per trade must produce larger drawdowns, all else equal."""
    r_multiples = np.array([-1.0, -1.0, 0.5, -1.0, 2.0] * 40)
    small = monte_carlo(r_multiples, runs=100, seed=5, risk_per_trade=0.01)
    large = monte_carlo(r_multiples, runs=100, seed=5, risk_per_trade=0.05)
    assert large.median_max_dd_pct > small.median_max_dd_pct


def test_permutation_mode_keeps_the_same_total_return() -> None:
    """Permuting order must not change the compounded outcome."""
    r_multiples = np.array([2.0, -1.0, 3.0, -2.0, 0.5])
    risk = 0.01
    report = monte_carlo(r_multiples, runs=20, seed=4, risk_per_trade=risk, resample=False)
    expected = (np.prod(1.0 + r_multiples * risk) - 1.0) * 100.0
    assert report.median_return_pct == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------- regimes


def test_trades_are_tagged_with_the_entry_regime() -> None:
    n = 600
    closes = list(np.linspace(100, 300, n))  # strong uptrend
    frame = make_frame(closes)
    trades = pd.DataFrame(
        {
            "entry_ts": [frame["ts"].iloc[-1]],
            "exit_ts": [frame["ts"].iloc[-1]],
            "r_multiple": [1.0],
            "return_pct": [1.0],
        }
    )
    tagged = attach_regimes(frame, trades, trend_n=100, slope_n=10, vol_n=50)
    assert tagged["regime"].iloc[0] == BULL


def test_regime_report_counts_positive_regimes() -> None:
    trades = pd.DataFrame(
        {
            "regime": [BULL] * 20 + [BEAR] * 20 + [SIDEWAYS] * 20,
            "r_multiple": [1.0] * 20 + [-1.0] * 20 + [0.2] * 20,
        }
    )
    report = evaluate_regimes(trades)
    # Bull and sideways are positive; bear is not.
    assert report.positive_regimes == 2
    assert report.stats[BULL].expectancy_r > 0
    assert report.stats[BEAR].expectancy_r < 0


def test_tiny_regime_sample_does_not_count_as_positive() -> None:
    """Two lucky bear trades must not be called "works in bear markets"."""
    trades = pd.DataFrame(
        {
            "regime": [BULL] * 100 + [BEAR] * 2,
            "r_multiple": [0.5] * 100 + [5.0] * 2,
        }
    )
    report = evaluate_regimes(trades)
    assert report.stats[BEAR].expectancy_r > 0
    # Bear is under the 5% minimum sample, so it must not be counted.
    assert report.positive_regimes == 1


def test_regime_report_on_empty_trades_notes_it() -> None:
    report = evaluate_regimes(pd.DataFrame(columns=["regime", "r_multiple"]))
    assert report.notes
    assert report.positive_regimes == 0


def test_current_regime_is_reported() -> None:
    frame = make_frame(list(np.linspace(100, 300, 500)))
    trades = pd.DataFrame(columns=["entry_ts", "exit_ts", "r_multiple", "return_pct"])
    report = evaluate_regimes(trades, frame=frame)
    assert report.current_regime in {BULL, BEAR, SIDEWAYS}
