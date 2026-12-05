"""Combined strategies: composition rules and preset behaviour.

The important properties: a combination produces one position series that flows
through the same engine as anything else, the three combine rules behave as
documented, and a flat member is "no opinion" rather than a vote against.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.strategies import COMBOS, get_combined, is_combined
from bot.strategies.base import FLAT, LONG, SHORT, RiskParams, Signals, Strategy
from bot.strategies.combined import (
    PRESETS,
    CombinedStrategy,
    CombineMode,
    Member,
    agreement_rate,
)
from conftest import make_frame


def _frame(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    closes = 100 + 9 * np.sin(t / 22.0) + np.cumsum(rng.normal(0, 0.4, n))
    closes = np.maximum(closes, 1.0)
    return make_frame(
        list(closes), highs=[c * 1.004 for c in closes], lows=[c * 0.996 for c in closes]
    )


class Fixed(Strategy):
    """Member that emits a fixed position series, for testing the rules."""

    name = "fixed"
    _series: tuple[int, ...] = (FLAT,)

    @classmethod
    def param_specs(cls):
        return ()

    def generate_signals(self, df: pd.DataFrame, *, risk=None) -> Signals:
        values = (self._series * len(df))[: len(df)]
        return Signals(pd.Series(values, index=df.index, dtype="int8"))


def _fixed(position: int, n: int) -> Member:
    """A member whose strategy always returns `position`. Patched via monkeypatch."""
    return Member(name="__fixed__", params={"position": position})


@pytest.fixture
def patch_fixed(monkeypatch):
    """Register a fake member strategy that reads its position from params."""
    from bot.strategies import STRATEGIES

    class PositionMember(Strategy):
        name = "__fixed__"

        @classmethod
        def param_specs(cls):
            from bot.strategies.base import ParamSpec

            return (ParamSpec("position", (-1, 0, 1)),)

        def generate_signals(self, df, *, risk=None) -> Signals:
            pos = int(self.params["position"])
            return Signals(pd.Series([pos] * len(df), index=df.index, dtype="int8"))

    monkeypatch.setitem(STRATEGIES, "__fixed__", PositionMember)
    return PositionMember


def _combo(members, mode=CombineMode.MAJORITY.value) -> CombinedStrategy:
    return CombinedStrategy(members, mode=mode, name="t")


# ------------------------------------------------------------- structure


def test_all_presets_build() -> None:
    for key in PRESETS:
        strategy = get_combined(f"combo:{key}")
        assert isinstance(strategy, CombinedStrategy)
        assert strategy.members
        assert strategy.mode in set(CombineMode)


def test_preset_names_are_exposed() -> None:
    assert set(COMBOS) == set(PRESETS)
    assert is_combined("combo:trend_and_reversion")
    assert not is_combined("ema_cross")


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError, match="unknown"):
        get_combined("combo:does_not_exist")


def test_empty_combination_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one member"):
        CombinedStrategy([])


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown combine mode"):
        CombinedStrategy([Member("ema_cross", {"fast": 8, "slow": 21})], mode="magic")


def test_describe_lists_members_and_mode() -> None:
    """Describe must expose the mode, without pinning a specific one.

    The chosen mode for a preset is a design decision that may change; the test
    asserts the structure is reported, not which rule a particular preset uses.
    """
    strategy = get_combined("combo:trend_and_reversion")
    described = strategy.describe()
    assert described["mode"] in {m.value for m in CombineMode}
    assert len(described["members"]) == 2
    assert all("strategy" in m and "weight" in m for m in described["members"])


# ------------------------------------------------------------- combine rules


def test_consensus_requires_every_member_to_agree(patch_fixed) -> None:
    frame = _frame(50)

    # Both long -> long.
    combo = _combo([_fixed(1, 50), _fixed(1, 50)], CombineMode.CONSENSUS.value)
    assert (combo.generate_signals(frame).position == LONG).all()

    # Both short -> short.
    combo = _combo([_fixed(-1, 50), _fixed(-1, 50)], CombineMode.CONSENSUS.value)
    assert (combo.generate_signals(frame).position == SHORT).all()

    # Split -> flat.
    combo = _combo([_fixed(1, 50), _fixed(-1, 50)], CombineMode.CONSENSUS.value)
    assert (combo.generate_signals(frame).position == FLAT).all()


def test_flat_member_blocks_consensus(patch_fixed) -> None:
    """A member with no setup cannot CONFIRM a signal, so consensus stays flat.

    This was originally written the other way round, treating a flat member as an
    abstention that did not block. That combination with the old rule meant a
    single voting member satisfied "consensus", which is not what the word means.
    Consensus buys unanimity: if one member is flat, unanimity does not exist.
    """
    frame = _frame(50)
    combo = _combo([_fixed(1, 50), _fixed(0, 50)], CombineMode.CONSENSUS.value)
    assert (combo.generate_signals(frame).position == FLAT).all()


def test_all_members_flat_gives_flat(patch_fixed) -> None:
    frame = _frame(50)
    combo = _combo([_fixed(0, 50), _fixed(0, 50)], CombineMode.CONSENSUS.value)
    assert (combo.generate_signals(frame).position == FLAT).all()


def test_majority_needs_more_than_half(patch_fixed) -> None:
    frame = _frame(50)
    # 2 of 3 long -> majority.
    combo = _combo([_fixed(1, 50), _fixed(1, 50), _fixed(-1, 50)], CombineMode.MAJORITY.value)
    assert (combo.generate_signals(frame).position == LONG).all()

    # 1 of 3 long -> no majority.
    combo = _combo([_fixed(1, 50), _fixed(-1, 50), _fixed(-1, 50)], CombineMode.MAJORITY.value)
    assert (combo.generate_signals(frame).position == SHORT).all()

    # 1 long, 1 short, 1 flat of 3 -> no majority either way.
    combo = _combo([_fixed(1, 50), _fixed(-1, 50), _fixed(0, 50)], CombineMode.MAJORITY.value)
    assert (combo.generate_signals(frame).position == FLAT).all()


def test_two_member_majority_requires_both(patch_fixed) -> None:
    """With two members, 'more than half' means both must agree."""
    frame = _frame(50)
    combo = _combo([_fixed(1, 50), _fixed(0, 50)], CombineMode.MAJORITY.value)
    assert (combo.generate_signals(frame).position == FLAT).all()


def test_weighted_lets_a_heavy_member_outvote(patch_fixed) -> None:
    frame = _frame(50)
    heavy = Member(name="__fixed__", params={"position": 1}, weight=3.0)
    light = Member(name="__fixed__", params={"position": -1}, weight=1.0)
    combo = _combo([heavy, light], CombineMode.WEIGHTED.value)
    assert (combo.generate_signals(frame).position == LONG).all()

    # Reverse the weights and the outcome flips.
    heavy_short = Member(name="__fixed__", params={"position": -1}, weight=3.0)
    light_long = Member(name="__fixed__", params={"position": 1}, weight=1.0)
    combo = _combo([heavy_short, light_long], CombineMode.WEIGHTED.value)
    assert (combo.generate_signals(frame).position == SHORT).all()


def test_combination_emits_only_valid_positions(patch_fixed) -> None:
    frame = _frame(120)
    for key in PRESETS:
        strategy = get_combined(f"combo:{key}")
        pos = strategy.generate_signals(frame).position
        assert set(np.unique(pos.to_numpy())) <= {LONG, SHORT, FLAT}


def test_combination_is_causal() -> None:
    """A combined strategy must not use future bars, like any other strategy."""
    frame = _frame(500)
    for key in ("trend_pair", "all_five"):
        strategy = get_combined(f"combo:{key}")
        full = strategy.generate_signals(frame).position
        prefix = get_combined(f"combo:{key}").generate_signals(frame.iloc[:350].copy()).position
        pd.testing.assert_series_equal(
            full.iloc[:350].reset_index(drop=True), prefix.reset_index(drop=True)
        )


def test_combination_takes_both_directions() -> None:
    """Across presets, at least one produces longs and one produces shorts."""
    frame = _frame(600)
    seen = set()
    for key in PRESETS:
        pos = get_combined(f"combo:{key}").generate_signals(frame).position
        seen.update(np.unique(pos.to_numpy()).tolist())
    assert LONG in seen
    assert SHORT in seen


# ------------------------------------------------------------- agreement


def test_agreement_rate_is_a_fraction() -> None:
    frame = _frame(400)
    members = PRESETS["trend_and_reversion"]["members"]
    rate = agreement_rate(frame, members)
    assert 0.0 <= rate <= 1.0


def test_agreement_rate_is_zero_when_members_never_coincide(patch_fixed) -> None:
    frame = _frame(60)
    rate = agreement_rate(frame, [_fixed(1, 60), _fixed(-1, 60)])
    assert rate == 0.0


def test_agreement_rate_is_one_when_members_always_agree(patch_fixed) -> None:
    frame = _frame(60)
    rate = agreement_rate(frame, [_fixed(1, 60), _fixed(1, 60)])
    assert rate == pytest.approx(1.0)


# --------------------------------------------------- integration with engine


def test_combination_runs_through_the_backtester() -> None:
    """The point of building it as a Strategy: it reuses the same engine."""
    from bot.backtest.costs import Costs
    from bot.backtest.runner import run_candidate, warmup_bars
    from bot.strategies.base import Candidate

    frame = _frame(800)
    strategy = get_combined("combo:trend_and_reversion")
    candidate = Candidate(strategy, RiskParams())
    warm = warmup_bars(candidate)
    trimmed = frame.iloc[warm:].reset_index(drop=True)

    result = run_candidate(trimmed, candidate, interval="1D", costs=Costs(), perp=False).result
    assert result.metrics.trades >= 0
    if not result.trades.empty:
        assert set(result.trades["side"].unique()) <= {float(LONG), float(SHORT)}


def test_consensus_is_stricter_than_majority() -> None:
    """Consensus can only ever trade less than or equal to majority.

    I first assumed a trend follower and a mean-reverter under CONSENSUS would
    never agree at all. On synthetic data they do (281 trades), so that assumption
    was wrong: the zero-trade outcome seen on real BTC is a property of that
    series, not of the composition. The general claim that does hold is the
    ordering: consensus <= majority, because consensus requires every active
    member to agree.
    """
    from bot.backtest.costs import Costs
    from bot.backtest.runner import run_candidate, warmup_bars
    from bot.strategies.base import Candidate

    members = [
        Member("ema_cross", {"fast": 12, "slow": 34}),
        Member("rsi_reversion", {"rsi_n": 14, "oversold": 30, "overbought": 70}),
    ]
    frame = _frame(1500)

    def trades_for(mode: str) -> int:
        combo = CombinedStrategy(members, mode=mode, name="c")
        candidate = Candidate(combo, RiskParams())
        warm = warmup_bars(candidate)
        return run_candidate(
            frame.iloc[warm:].reset_index(drop=True),
            candidate,
            interval="1D",
            costs=Costs(),
            perp=False,
        ).result.metrics.trades

    assert trades_for(CombineMode.CONSENSUS.value) <= trades_for(CombineMode.MAJORITY.value)


def test_shipped_trend_reversion_preset_actually_trades() -> None:
    """The preset must not be the no-trade combination above."""
    from bot.backtest.costs import Costs
    from bot.backtest.runner import run_candidate, warmup_bars
    from bot.strategies.base import Candidate

    combo = get_combined("combo:trend_and_reversion")
    frame = _frame(1500)
    candidate = Candidate(combo, RiskParams())
    warm = warmup_bars(candidate)
    result = run_candidate(
        frame.iloc[warm:].reset_index(drop=True),
        candidate,
        interval="1D",
        costs=Costs(),
        perp=False,
    ).result
    assert result.metrics.trades > 0
