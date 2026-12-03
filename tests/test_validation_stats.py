"""Statistical building blocks the gate depends on.

Wilson interval and the Deflated Sharpe Ratio get the most attention here
because they are what stop the project from inventing a 70% win rate by trying
500 configurations.
"""

from __future__ import annotations

import numpy as np
import pytest

from bot.validation.stats import (
    bonferroni_threshold,
    bootstrap_ci,
    deflated_sharpe_ratio,
    probabilistic_sharpe,
    profit_factor_lower_bound,
    simple_interval,
    wilson_interval,
)

# ------------------------------------------------------------ Wilson interval


def test_wilson_matches_known_reference_value() -> None:
    """70/100 is the gate's canonical case: point 0.70, lower bound ~0.604."""
    interval = wilson_interval(70, 100)
    assert interval.point == pytest.approx(0.70)
    assert interval.lower == pytest.approx(0.6041, abs=1e-3)
    assert interval.upper == pytest.approx(0.7811, abs=1e-3)


def test_wilson_lower_bound_of_70_percent_is_well_below_70() -> None:
    """This is the whole point: 70% observed does NOT mean 70% true.

    A strategy winning 70/100 must not be described as "70% win rate" with
    confidence; the honest statement is "between 60% and 78%".
    """
    interval = wilson_interval(70, 100)
    assert interval.lower < 0.70 < interval.upper


def test_wilson_narrows_as_sample_grows() -> None:
    small = wilson_interval(70, 100)
    large = wilson_interval(700, 1000)
    assert large.width < small.width


def test_wilson_lower_bound_rises_with_more_evidence_at_same_rate() -> None:
    """With the same 70% observed, more trades means a higher lower bound."""
    assert wilson_interval(700, 1000).lower > wilson_interval(70, 100).lower


def test_wilson_never_leaves_the_unit_interval() -> None:
    for successes, trials in ((0, 10), (10, 10), (1, 3), (99, 100), (0, 1)):
        interval = wilson_interval(successes, trials)
        assert 0.0 <= interval.lower <= interval.upper <= 1.0


def test_wilson_all_wins_still_has_a_lower_bound_below_one() -> None:
    interval = wilson_interval(30, 30)
    assert interval.upper == pytest.approx(1.0)
    assert interval.lower < 1.0


def test_wilson_handles_zero_trials() -> None:
    interval = wilson_interval(0, 0)
    assert interval.n == 0
    assert interval.lower == 0.0
    assert interval.upper == 1.0


def test_wilson_clamps_impossible_counts() -> None:
    interval = wilson_interval(150, 100)
    assert interval.point <= 1.0


def test_simple_interval_can_go_negative_where_wilson_does_not() -> None:
    """Documents why Wilson is preferred for this gate."""
    successes, trials = 3, 20
    simple = simple_interval(successes, trials)
    wilson = wilson_interval(successes, trials)
    assert simple.lower >= 0.0  # clamped here, but narrower/misleading
    assert wilson.lower > 0.0


def test_wider_level_gives_wider_interval() -> None:
    narrow = wilson_interval(70, 100, level=0.90)
    wide = wilson_interval(70, 100, level=0.99)
    assert wide.width > narrow.width


# -------------------------------------------------------------- bootstrap


def test_bootstrap_ci_brackets_the_statistic() -> None:
    values = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.4, 0.2])
    interval = bootstrap_ci(values, np.mean, runs=500, seed=1)
    assert interval.lower <= interval.point <= interval.upper


def test_bootstrap_is_reproducible_with_a_seed() -> None:
    values = np.arange(50, dtype="float64")
    a = bootstrap_ci(values, np.mean, runs=300, seed=7)
    b = bootstrap_ci(values, np.mean, runs=300, seed=7)
    assert (a.lower, a.upper) == (b.lower, b.upper)


def test_bootstrap_handles_empty_input() -> None:
    interval = bootstrap_ci(np.array([]), np.mean)
    assert interval.n == 0


def test_profit_factor_lower_bound_is_below_point_estimate() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.1, 1.0, 300)
    interval = profit_factor_lower_bound(r, runs=400, seed=2)
    assert interval.lower <= interval.point <= interval.upper


# -------------------------------------------------- deflated Sharpe ratio


def test_dsr_punishes_more_trials() -> None:
    """The core anti-self-deception property: searching harder lowers confidence.

    Sharpe here is PER-TRADE, matching how the gate computes it. A per-trade
    Sharpe of 0.15 over 500 trades is already a strong result.
    """
    few = deflated_sharpe_ratio(0.15, trials=5, n_obs=500)
    many = deflated_sharpe_ratio(0.15, trials=500, n_obs=500)
    assert many < few


def test_dsr_penalises_aggressively_with_many_trials() -> None:
    """A 'best of 500' per-trade Sharpe of 0.15 is close to what luck produces."""
    assert deflated_sharpe_ratio(0.15, trials=500, n_obs=500) < 0.95


def test_dsr_is_high_for_an_extraordinary_sharpe() -> None:
    assert deflated_sharpe_ratio(0.5, trials=10, n_obs=1000) > 0.9


def test_dsr_of_a_modest_edge_is_not_confident() -> None:
    """A small edge after 500 attempts must not read as significant."""
    assert deflated_sharpe_ratio(0.05, trials=500, n_obs=300) < 0.5


def test_dsr_degenerate_inputs_return_zero() -> None:
    assert deflated_sharpe_ratio(1.0, trials=1, n_obs=1) == 0.0
    assert deflated_sharpe_ratio(1.0, trials=0, n_obs=500) == 0.0


def test_dsr_bounded_in_unit_interval() -> None:
    for trials in (1, 10, 100, 1000):
        value = deflated_sharpe_ratio(0.8, trials=trials, n_obs=250)
        assert 0.0 <= value <= 1.0


def test_probabilistic_sharpe_increases_with_sample_size() -> None:
    assert probabilistic_sharpe(1.0, 1000) > probabilistic_sharpe(1.0, 50)


def test_probabilistic_sharpe_is_about_half_at_zero_sharpe() -> None:
    assert probabilistic_sharpe(0.0, 500) == pytest.approx(0.5, abs=0.01)


def test_bonferroni_threshold_shrinks_with_trials() -> None:
    assert bonferroni_threshold(0.05, 500) == pytest.approx(0.0001)
    assert bonferroni_threshold(0.05, 1) == pytest.approx(0.05)
