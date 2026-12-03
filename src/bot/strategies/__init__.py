"""Strategy registry.

Importing this module is the single way to enumerate strategies, so the CLI,
backtester and gate all see the same set.
"""

from __future__ import annotations

from bot.strategies.base import Candidate, Strategy, build_candidates
from bot.strategies.bollinger import BollingerReversion
from bot.strategies.donchian_breakout import DonchianBreakout
from bot.strategies.ema_cross import EmaCross
from bot.strategies.momentum import MomentumVolFilter
from bot.strategies.rsi_reversion import RsiReversion

STRATEGIES: dict[str, type[Strategy]] = {
    EmaCross.name: EmaCross,
    RsiReversion.name: RsiReversion,
    DonchianBreakout.name: DonchianBreakout,
    BollingerReversion.name: BollingerReversion,
    MomentumVolFilter.name: MomentumVolFilter,
}


def get_strategy(name: str) -> type[Strategy]:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise KeyError(f"unknown strategy {name!r}; available: {', '.join(STRATEGIES)}") from None


def all_candidates(strategy_names: list[str] | None = None) -> list[Candidate]:
    classes = (
        [get_strategy(n) for n in strategy_names] if strategy_names else list(STRATEGIES.values())
    )
    return build_candidates(classes)
