"""Statistics that the gate depends on.

These are deliberately small, explicit implementations rather than library calls,
because the gate's decisions hinge on their exact definitions and they need to be
auditable and testable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

EPS = 1e-12


@dataclass(frozen=True, slots=True)
class Interval:
    point: float
    lower: float
    upper: float
    n: int
    level: float

    @property
    def width(self) -> float:
        return self.upper - self.lower


def wilson_interval(successes: int, trials: int, level: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it behaves sanely for small
    samples and proportions near 0 or 1, which is exactly where a win-rate gate
    operates. With 100 trades the normal approximation can produce a lower bound
    below zero; Wilson never does.

    Returns the interval on the proportion in [0, 1].
    """
    if trials <= 0:
        return Interval(point=0.0, lower=0.0, upper=1.0, n=0, level=level)
    successes = max(0, min(successes, trials))
    p = successes / trials
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / trials
    centre = (p + z2 / (2.0 * trials)) / denom
    margin = (z / denom) * np.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials**2))
    lower = max(0.0, float(centre - margin))
    upper = min(1.0, float(centre + margin))
    return Interval(point=float(p), lower=lower, upper=upper, n=trials, level=level)


def simple_interval(successes: int, trials: int, level: float = 0.95) -> Interval:
    """Normal-approximation interval, kept for comparison in reports."""
    if trials <= 0:
        return Interval(point=0.0, lower=0.0, upper=1.0, n=0, level=level)
    p = successes / trials
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    se = float(np.sqrt(p * (1.0 - p) / trials))
    return Interval(
        point=float(p),
        lower=max(0.0, p - z * se),
        upper=min(1.0, p + z * se),
        n=trials,
        level=level,
    )


def bootstrap_ci(
    values: np.ndarray | list[float],
    statistic,
    *,
    runs: int = 2000,
    level: float = 0.95,
    seed: int = 42,
) -> Interval:
    """Percentile bootstrap of a statistic over i.i.d. resamples."""
    arr = np.asarray(values, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return Interval(0.0, 0.0, 0.0, 0, level)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(runs, arr.size))
    stats_arr = np.array([statistic(arr[row]) for row in idx], dtype="float64")
    alpha = (1.0 - level) / 2.0
    return Interval(
        point=float(statistic(arr)),
        lower=float(np.quantile(stats_arr, alpha)),
        upper=float(np.quantile(stats_arr, 1.0 - alpha)),
        n=int(arr.size),
        level=level,
    )


def expected_max_sharpe(trials: int, sr_std: float) -> float:
    """Expected maximum of `trials` independent Sharpe estimates.

    Approximated from the expected maximum of N standard normal draws (Bailey &
    Lopez de Prado 2014). This is the selection bias you get for free simply by
    trying N things and keeping the best.
    """
    if trials <= 1:
        return 0.0
    euler_gamma = 0.5772156649
    z1 = float(stats.norm.ppf(1.0 - 1.0 / trials))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (trials * np.e)))
    return sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)


def deflated_sharpe_ratio(
    observed_sr: float,
    trials: int,
    *,
    n_obs: int,
    sr_std: float | None = None,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Bailey & Lopez de Prado's Deflated Sharpe Ratio, as a probability.

    Multiple-testing control. If you try 500 configurations, the best in-sample
    Sharpe is inflated by selection alone. DSR asks: given that many attempts,
    what is the probability the true Sharpe exceeds what selection would have
    produced by chance?

    IMPORTANT: ``observed_sr`` must be the Sharpe of the return series at its own
    observation frequency (per-trade or per-bar), NOT annualised. A per-trade
    Sharpe of 0.15 over 500 trades is roughly a 3.3 annualised Sharpe; feeding an
    annualised number in here would make every result look exceptional.

    ``sr_std`` is the standard deviation of Sharpe estimates across the trials you
    ran. Passing the real cross-sectional spread is what makes the correction
    honest; when omitted it is estimated from the sample length, which is the
    conservative choice for a single-series shortcut.

    A naive "best of 500" result that looks impressive often deflates to a
    probability near 0.5, i.e. indistinguishable from luck.
    """
    if n_obs < 2 or trials < 1:
        return 0.0

    sr = float(observed_sr)
    # Variance of the Sharpe estimator, adjusted for non-normality.
    var_term = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if var_term <= 0:
        return 0.0
    sr_variance = var_term / max(n_obs - 1, 1)
    sr_sd = float(np.sqrt(sr_variance))

    spread = sr_std if sr_std is not None else sr_sd
    benchmark = expected_max_sharpe(trials, spread)

    z = (sr - benchmark) / sr_sd
    return float(stats.norm.cdf(z))


def probabilistic_sharpe(
    observed_sr: float, n_obs: int, *, skew: float = 0.0, kurtosis: float = 3.0
) -> float:
    """Probability that the true Sharpe exceeds zero (single test, no selection)."""
    if n_obs < 2:
        return 0.0
    denom = 1.0 - skew * observed_sr + (kurtosis - 1.0) / 4.0 * observed_sr**2
    if denom <= 0:
        return 0.0
    z = observed_sr * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(stats.norm.cdf(z))


def bonferroni_threshold(alpha: float, trials: int) -> float:
    """Per-test significance level controlling family-wise error."""
    return alpha / max(trials, 1)


def profit_factor_lower_bound(
    r_multiples: np.ndarray, *, runs: int = 2000, level: float = 0.95, seed: int = 42
) -> Interval:
    """Bootstrap interval for profit factor, robust to a few outsized winners."""
    arr = np.asarray(r_multiples, dtype="float64")
    arr = arr[np.isfinite(arr)]

    def _pf(sample: np.ndarray) -> float:
        win = float(sample[sample > 0].sum())
        loss = float(-sample[sample < 0].sum())
        if loss < EPS:
            return float("inf") if win > 0 else 0.0
        return win / loss

    return bootstrap_ci(arr, _pf, runs=runs, level=level, seed=seed)
