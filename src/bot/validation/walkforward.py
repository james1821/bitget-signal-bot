"""Rolling walk-forward validation.

The only honest way to estimate a strategy's edge with parameters tuned on data
is to tune on one window and measure on the *next*, never-seen window.

Two details that are easy to get wrong and change results materially:

1. **Warm-up inside the test window.** A 200-period channel is undefined at the
   start of a test slice. The test run therefore receives ``warmup`` bars from
   *before* the test start so indicators are valid on bar one, but only trades
   entered at or after the test start are counted. Without this, early test
   trades are silently skipped and the result looks artificially sparse.
2. **Selection uses train only.** The best configuration is chosen by score on
   the train slice. The test slice is never consulted for choosing anything, so
   the concatenated test trades are genuinely out-of-sample.

The number of configurations evaluated is recorded per fold, because Phase 4
needs it for multiple-testing correction. Under-reporting this is the single
easiest way to manufacture a fake edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs
from bot.backtest.engine import BacktestResult
from bot.backtest.runner import CandidateResult, run_candidate, warmup_bars
from bot.features.regimes import label_regimes
from bot.strategies.base import Candidate

EPS = 1e-12


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    train_bars: int = 1000
    test_bars: int = 250
    step_bars: int = 250
    min_train_trades: int = 20
    # Score used to pick a configuration on the train slice.
    objective: str = "expectancy_r"
    # When True, no per-fold optimisation happens: the single supplied
    # candidate is applied unchanged to every test fold. This is the honest
    # walk-forward mode once parameters have been fixed from a stable plateau.
    fixed_parameters: bool = False

    def __post_init__(self) -> None:
        if self.train_bars < 50 or self.test_bars < 20 or self.step_bars < 1:
            raise ValueError("walk-forward windows are too small to be meaningful")
        if self.objective not in {"expectancy_r", "profit_factor", "sharpe"}:
            raise ValueError(f"unsupported objective {self.objective!r}")


@dataclass(slots=True)
class Fold:
    index: int
    train_start_ts: int
    train_end_ts: int
    test_start_ts: int
    test_end_ts: int
    chosen: str | None
    train_metrics: dict[str, float] | None
    test_trades: int
    test_expectancy_r: float
    trials: int
    # The actual chosen candidate, kept so robustness sweeps do not have to
    # re-parse a display string (which silently loses the risk-parameter grid).
    chosen_candidate: Candidate | None = None


@dataclass(slots=True)
class OOSResult:
    trades: pd.DataFrame
    folds: list[Fold] = field(default_factory=list)
    trials: int = 0
    config: WalkForwardConfig | None = None
    bars_tested: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.trades.empty

    @property
    def fold_count(self) -> int:
        return len(self.folds)

    def expectancy_series(self) -> np.ndarray:
        if self.trades.empty:
            return np.zeros(0)
        return self.trades["r_multiple"].to_numpy(dtype="float64")


def _score(result: BacktestResult, objective: str) -> float:
    m = result.metrics
    if m.trades == 0:
        return -np.inf
    if objective == "expectancy_r":
        return m.expectancy_r
    if objective == "profit_factor":
        # Guard the unbounded case so a single winner cannot dominate selection.
        return min(m.profit_factor, 10.0)
    return m.sharpe


def fold_windows(n_bars: int, cfg: WalkForwardConfig):
    """Yield (train_start, train_end, test_start, test_end) index tuples."""
    start = 0
    while True:
        train_start = start
        train_end = train_start + cfg.train_bars
        test_end = train_end + cfg.test_bars
        if test_end > n_bars:
            return
        yield train_start, train_end, train_end, test_end
        start += cfg.step_bars


def walk_forward(
    frame: pd.DataFrame,
    candidates: list[Candidate],
    *,
    interval: str,
    costs: Costs,
    perp: bool,
    cfg: WalkForwardConfig,
) -> OOSResult:
    """Run rolling walk-forward and return the concatenated OOS trade record."""
    if frame.empty:
        return OOSResult(trades=pd.DataFrame(), config=cfg, notes=["empty frame"])

    index = frame.reset_index(drop=True)
    regime_labels = label_regimes(index) if "close" in index else None
    regime_lookup = (
        pd.Series(regime_labels.to_numpy(), index=index["ts"].to_numpy())
        if regime_labels is not None
        else None
    )
    folds: list[Fold] = []
    collected: list[pd.DataFrame] = []
    trials = 0
    bars_tested = 0

    for fold_index, (train_start, train_end, test_start, test_end) in enumerate(
        fold_windows(len(index), cfg)
    ):
        train_slice = index.iloc[train_start:train_end].reset_index(drop=True)
        if len(train_slice) < cfg.train_bars:
            continue

        if cfg.fixed_parameters:
            if len(candidates) != 1:
                raise ValueError("fixed_parameters requires exactly one candidate")
            chosen_candidate = candidates[0]
            trials += 1
            train_metrics: dict[str, float] | None = None
        else:
            best: CandidateResult | None = None
            best_score = -np.inf

            for candidate in candidates:
                warm = warmup_bars(candidate)
                trimmed = train_slice.iloc[warm:].reset_index(drop=True)
                if len(trimmed) < 30:
                    trials += 1
                    continue
                try:
                    result = run_candidate(
                        trimmed, candidate, interval=interval, costs=costs, perp=perp
                    )
                except ValueError:
                    trials += 1
                    continue
                trials += 1
                if result.result.metrics.trades < cfg.min_train_trades:
                    continue
                score = _score(result.result, cfg.objective)
                if score > best_score:
                    best_score = score
                    best = result

            if best is None:
                folds.append(
                    Fold(
                        index=fold_index,
                        train_start_ts=int(index["ts"].iloc[train_start]),
                        train_end_ts=int(index["ts"].iloc[train_end - 1]),
                        test_start_ts=int(index["ts"].iloc[test_start]),
                        test_end_ts=int(index["ts"].iloc[test_end - 1]),
                        chosen=None,
                        train_metrics=None,
                        test_trades=0,
                        test_expectancy_r=0.0,
                        trials=trials,
                    )
                )
                continue
            chosen_candidate = best.candidate
            train_metrics = best.result.metrics.as_row()

        # Test slice includes warm-up from before the test start so indicators are
        # valid immediately; trades are then clipped to the test window.
        warm = warmup_bars(chosen_candidate)
        warm_start = max(0, test_start - warm)
        test_slice = index.iloc[warm_start:test_end].reset_index(drop=True)
        if len(test_slice) < 30:
            continue

        test_result = run_candidate(
            test_slice, chosen_candidate, interval=interval, costs=costs, perp=perp
        )
        trades = test_result.result.trades
        test_start_ts = int(index["ts"].iloc[test_start])
        if not trades.empty:
            trades = trades[trades["entry_ts"] >= test_start_ts].copy()
            trades["fold"] = fold_index
            trades["strategy"] = chosen_candidate.strategy.name
            trades["params"] = ",".join(
                f"{k}={v}" for k, v in sorted(chosen_candidate.strategy.params.items())
            )
            if regime_lookup is not None:
                trades["regime"] = (
                    regime_lookup.reindex(trades["entry_ts"].to_numpy())
                    .fillna("sideways")
                    .to_numpy()
                )
            else:
                trades["regime"] = "sideways"
            collected.append(trades)
            bars_tested += len(test_slice)

        test_r = trades["r_multiple"].to_numpy(dtype="float64") if not trades.empty else np.zeros(0)
        folds.append(
            Fold(
                index=fold_index,
                train_start_ts=int(index["ts"].iloc[train_start]),
                train_end_ts=int(index["ts"].iloc[train_end - 1]),
                test_start_ts=test_start_ts,
                test_end_ts=int(index["ts"].iloc[test_end - 1]),
                chosen=chosen_candidate.key,
                train_metrics=train_metrics,
                test_trades=len(trades),
                test_expectancy_r=float(test_r.mean()) if test_r.size else 0.0,
                trials=trials,
                chosen_candidate=chosen_candidate,
            )
        )

    if collected:
        trades = pd.concat(collected, ignore_index=True).sort_values("entry_ts")
        trades = trades.reset_index(drop=True)
    else:
        trades = pd.DataFrame()

    return OOSResult(
        trades=trades,
        folds=folds,
        trials=trials,
        config=cfg,
        bars_tested=bars_tested,
    )


def oos_metrics(result: OOSResult, *, risk_per_trade: float = 0.01) -> dict[str, float]:
    """Aggregate metrics over the concatenated OOS trades.

    Equity compounds on **R-multiples** at ``risk_per_trade`` of equity per 1R,
    matching the Monte Carlo convention. Compounding raw price returns would
    assume the whole account is committed to every trade and overstate drawdown
    by roughly an order of magnitude.
    """
    if result.trades.empty:
        return {
            "trades": 0.0,
            "win_rate": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_pct": 0.0,
            "total_return_pct": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
        }
    r = result.trades["r_multiple"].to_numpy(dtype="float64")
    r = r[np.isfinite(r)]
    wins = r[r > 0]
    losses = r[r < 0]
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    pf = (gross_win / gross_loss) if gross_loss > EPS else (float("inf") if gross_win else 0.0)

    step_returns = np.clip(r * risk_per_trade, -0.999, None)
    curve = np.concatenate([[1.0], np.cumprod(1.0 + step_returns)])
    running_max = np.maximum.accumulate(curve)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (curve - running_max) / running_max
    max_dd = float(-np.nanmin(dd) * 100.0) if np.isfinite(dd).any() else 0.0

    return {
        "trades": float(r.size),
        "win_rate": float(wins.size / r.size) if r.size else 0.0,
        "expectancy_r": float(r.mean()) if r.size else 0.0,
        "profit_factor": float(pf),
        "max_dd_pct": max_dd,
        "total_return_pct": float((curve[-1] - 1.0) * 100.0),
        "avg_win_r": float(wins.mean()) if wins.size else 0.0,
        "avg_loss_r": float(losses.mean()) if losses.size else 0.0,
    }
