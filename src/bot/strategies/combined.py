"""Combined strategies: several signals voting on one position.

Why combine at all is worth stating, because it is easy to combine things that
should not be combined. Two strategies agree-add when their signals are
*different enough* that one's losing trades are not the other's. If two
strategies are highly correlated, averaging them just halves the position size
and adds no information.

The three combination rules here are deliberately simple and auditable:

- **consensus**: every member must agree. Fewest trades, highest precision.
- **majority**: more than half must agree. The middle ground.
- **weighted**: each member votes with a weight; sign of the total decides.

A member that is flat counts as "no opinion" rather than a vote against, because
a strategy with no setup is not evidence that the trade is bad.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class CombineMode(StrEnum):
    CONSENSUS = "consensus"
    MAJORITY = "majority"
    WEIGHTED = "weighted"


@dataclass(frozen=True, slots=True)
class Member:
    """One strategy inside a combination, with its vote weight."""

    name: str
    params: dict[str, float | int]
    weight: float = 1.0


class CombinedStrategy(Strategy):
    """Runs several strategies and turns their positions into one position.

    The combination is a real strategy, not a wrapper around the backtester: it
    emits a single position series, so it flows through the same engine, costs
    and exit rules as anything else. That means a combined result is directly
    comparable to a single-strategy result.
    """

    asset_classes = ("crypto", "tokenised_stock", "etf", "commodity", "other")

    def __init__(
        self,
        members: Sequence[Member],
        *,
        mode: str = CombineMode.MAJORITY.value,
        name: str = "combined",
    ) -> None:
        if not members:
            raise ValueError("a combined strategy needs at least one member")
        try:
            parsed_mode = CombineMode(mode)
        except ValueError:
            valid = ", ".join(m.value for m in CombineMode)
            raise ValueError(f"unknown combine mode {mode!r}; choose from {valid}") from None
        self.members = list(members)
        self.mode = parsed_mode
        self.name = name
        super().__init__()

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        # Composition is declared by construction, not searched, so there is no
        # grid. Phase 3 treats a combined strategy as a single candidate.
        return ()

    def describe(self):
        return {
            "name": self.name,
            "mode": self.mode.value,
            "members": [
                {"strategy": m.name, "params": m.params, "weight": m.weight} for m in self.members
            ],
        }

    def _member_positions(self, df: pd.DataFrame, risk: RiskParams | None) -> list[np.ndarray]:
        from bot.strategies import STRATEGIES

        out: list[np.ndarray] = []
        for member in self.members:
            cls = STRATEGIES.get(member.name)
            if cls is None:
                raise ValueError(f"unknown member strategy {member.name!r}")
            instance = cls(**member.params)
            signals = instance.generate_signals(df, risk=risk)
            out.append(signals.position.to_numpy(dtype="int16"))
        return out

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        if not self.members:
            return Signals(pd.Series(FLAT, index=df.index, dtype="int8"))

        positions = self._member_positions(df, risk)
        stacked = np.vstack(positions)
        n_bars = stacked.shape[1]
        combined = np.full(n_bars, FLAT, dtype="int8")

        if self.mode is CombineMode.CONSENSUS:
            # Every member must vote, and they must all vote the same way.
            #
            # An earlier version compared votes_long == active, where `active`
            # was the count of non-flat members. With a single voter that is
            # 1 == 1, so ONE member alone satisfied "consensus" and a two-member
            # combination traded on one member's opinion. On real data this
            # inflated consensus to 281 trades while true agreement was zero.
            # Abstemions are treated as disagreement here: a member with no
            # setup cannot confirm that the others are right.
            n_members = stacked.shape[0]
            votes_long = (stacked == LONG).sum(axis=0)
            votes_short = (stacked == SHORT).sum(axis=0)
            combined[votes_long == n_members] = LONG
            combined[votes_short == n_members] = SHORT

        elif self.mode is CombineMode.MAJORITY:
            # More than half of ALL members must agree. Non-voters count against,
            # so a majority needs genuine conviction across the group.
            n_members = stacked.shape[0]
            needed = n_members / 2.0
            combined[(stacked == LONG).sum(axis=0) > needed] = LONG
            combined[(stacked == SHORT).sum(axis=0) > needed] = SHORT

        else:  # WEIGHTED
            # Weigh each SIDE independently: total weight voting long versus
            # total weight voting short. The larger side wins.
            #
            # A signed sum normalised by total absolute weight looks equivalent
            # but is not: weights of 3 (long) and 1 (short) give 2/4 = 0.5,
            # which fails a "> 0.5" test despite 75% of the book being long.
            # Summing per side has no such edge case and is easier to reason
            # about in the UI.
            magnitudes = np.array([abs(m.weight) for m in self.members], dtype="float64")
            long_weight = ((stacked == LONG) * magnitudes[:, None]).sum(axis=0)
            short_weight = ((stacked == SHORT) * magnitudes[:, None]).sum(axis=0)
            combined[long_weight > short_weight] = LONG
            combined[short_weight > long_weight] = SHORT
            # A flat tie stays flat, which is the honest outcome.

        return Signals(pd.Series(combined, index=df.index, dtype="int8"))


# ------------------------------------------------------------------ presets
# Named combinations that make sense together. Each pairs a trend-follower with a
# mean-reverter, because those two families fail in opposite conditions: a trend
# system bleeds in chop, a reversion system bleeds in a strong trend. Combining
# them is the standard reason to bother.


def _member(name: str, **params) -> Member:
    return Member(name=name, params=params)


PRESETS: dict[str, dict] = {
    "trend_and_reversion": {
        "label": "Trend + mean reversion",
        "why": (
            "Trend fails in chop, reversion fails in trends, so they disagree by "
            "design. Under CONSENSUS or a 2-member MAJORITY they can never both "
            "agree and the combination never trades. WEIGHTED lets the trend "
            "member carry the position while reversion can only veto a tie."
        ),
        "mode": CombineMode.WEIGHTED.value,
        "members": [
            Member("ema_cross", {"fast": 12, "slow": 34}, weight=2.0),
            Member("rsi_reversion", {"rsi_n": 14, "oversold": 30, "overbought": 70}, weight=1.0),
        ],
    },
    "trend_pair": {
        "label": "Two trend systems",
        "why": "Different horizons must agree before entering: slower, fewer trades.",
        "mode": CombineMode.CONSENSUS.value,
        "members": [
            _member("ema_cross", fast=8, slow=21),
            _member("donchian_breakout", channel=20),
        ],
    },
    "breakout_momentum": {
        "label": "Breakout + momentum",
        "why": "Both want expansion; consensus filters out weak breakouts.",
        "mode": CombineMode.CONSENSUS.value,
        "members": [
            _member("donchian_breakout", channel=20),
            _member("momentum_vol", mom_n=20, threshold_atr=1.0, vol_cap_pct=0.7),
        ],
    },
    "reversion_pair": {
        "label": "Two reversion systems",
        "why": "RSI and Bollinger measure stretch differently; agreement is stronger.",
        "mode": CombineMode.CONSENSUS.value,
        "members": [
            _member("rsi_reversion", rsi_n=14, oversold=30, overbought=70),
            _member("bollinger", bb_n=20, k=2.0, squeeze_pct=0.0),
        ],
    },
    "all_five": {
        "label": "All five, weighted",
        "why": "Broadest vote. Trend members carry more weight than fast reversion.",
        "mode": CombineMode.WEIGHTED.value,
        "members": [
            Member("ema_cross", {"fast": 12, "slow": 34}, weight=1.5),
            Member("donchian_breakout", {"channel": 20}, weight=1.0),
            Member(
                "momentum_vol", {"mom_n": 20, "threshold_atr": 1.0, "vol_cap_pct": 0.7}, weight=1.0
            ),
            Member("rsi_reversion", {"rsi_n": 14, "oversold": 30, "overbought": 70}, weight=1.0),
            Member("bollinger", {"bb_n": 20, "k": 2.0, "squeeze_pct": 0.0}, weight=1.0),
        ],
    },
}


def build_preset(name: str) -> CombinedStrategy:
    """Instantiate a named combination."""
    spec = PRESETS.get(name)
    if spec is None:
        raise ValueError(f"unknown combo preset {name!r}; choose from {', '.join(PRESETS)}")
    return CombinedStrategy(
        spec["members"],
        mode=spec["mode"],
        name=f"combo:{name}",
    )


def preset_labels() -> dict[str, str]:
    return {key: spec["label"] for key, spec in PRESETS.items()}


def agreement_rate(
    df: pd.DataFrame, members: Sequence[Member], *, risk: RiskParams | None = None
) -> float:
    """Fraction of bars where at least two members take the same non-flat side.

    Reported alongside a combined result because a combination whose members
    almost never agree will simply produce very few trades, and seeing the
    agreement rate explains that immediately.
    """
    strat = CombinedStrategy(members, mode=CombineMode.MAJORITY.value, name="probe")
    positions = strat._member_positions(df, risk)
    if not positions:
        return 0.0
    stacked = np.vstack(positions)
    longs = (stacked == LONG).sum(axis=0)
    shorts = (stacked == SHORT).sum(axis=0)
    agree = ((longs >= 2) | (shorts >= 2)).mean()
    return float(agree)
