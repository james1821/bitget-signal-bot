"""Strategy registry.

Importing this module is the single way to enumerate strategies, so the CLI,
backtester and gate all see the same set.
"""

from __future__ import annotations

from collections.abc import Iterable

from bot.strategies.base import Candidate, RiskParams, Strategy, build_candidates
from bot.strategies.bollinger import BollingerReversion
from bot.strategies.combined import PRESETS, CombinedStrategy, build_preset, preset_labels
from bot.strategies.donchian_breakout import DonchianBreakout
from bot.strategies.ema_cross import EmaCross
from bot.strategies.extended import (
    AdxTrend,
    KeltnerChannel,
    MacdMomentum,
    RegimeTrend,
    Supertrend,
    ZScoreReversion,
)
from bot.strategies.luxalgo import LUX_STRATEGIES
from bot.strategies.momentum import MomentumVolFilter
from bot.strategies.rsi_reversion import RsiReversion

STRATEGIES: dict[str, type[Strategy]] = {
    EmaCross.name: EmaCross,
    RsiReversion.name: RsiReversion,
    DonchianBreakout.name: DonchianBreakout,
    BollingerReversion.name: BollingerReversion,
    MomentumVolFilter.name: MomentumVolFilter,
    Supertrend.name: Supertrend,
    AdxTrend.name: AdxTrend,
    KeltnerChannel.name: KeltnerChannel,
    ZScoreReversion.name: ZScoreReversion,
    MacdMomentum.name: MacdMomentum,
    RegimeTrend.name: RegimeTrend,
}
STRATEGIES.update({cls.name: cls for cls in LUX_STRATEGIES})

# Combinations are named instances rather than classes, since each is a specific
# composition. Exposed through the same lookup so the tester and backtester can
# treat them uniformly.
COMBOS: dict[str, str] = preset_labels()


def get_combined(name: str) -> CombinedStrategy:
    """Instantiate a named combination, e.g. 'combo:trend_and_reversion'."""
    return build_preset(name.removeprefix("combo:"))


def is_combined(name: str) -> bool:
    return name in get_combined_names()


def get_combined_names() -> set[str]:
    return {f"combo:{key}" for key in PRESETS}


def get_strategy(name: str) -> type[Strategy]:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise KeyError(f"unknown strategy {name!r}; available: {', '.join(STRATEGIES)}") from None


def all_candidates(
    strategy_names: list[str] | None = None,
    risk_grid: Iterable[RiskParams] | None = None,
) -> list[Candidate]:
    classes = (
        [get_strategy(n) for n in strategy_names] if strategy_names else list(STRATEGIES.values())
    )
    return build_candidates(classes, risk_grid)


__all__ = [
    "COMBOS",
    "PRESETS",
    "STRATEGIES",
    "Candidate",
    "CombinedStrategy",
    "Strategy",
    "all_candidates",
    "build_candidates",
    "build_preset",
    "get_combined",
    "get_strategy",
    "is_combined",
    "preset_labels",
]
