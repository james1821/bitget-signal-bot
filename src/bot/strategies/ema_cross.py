"""EMA trend-following crossover (long and short).

Entry state persists while the fast EMA stays on the winning side of the slow
one, so a trend is held rather than re-entered every bar.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bot.features.indicators import ema
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class EmaCross(Strategy):
    name = "ema_cross"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("fast", (8, 12, 20)),
            ParamSpec("slow", (21, 34, 55, 89)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        fast_n = int(self.params["fast"])
        slow_n = int(self.params["slow"])
        if fast_n >= slow_n:
            # Reject nonsensical combos instead of silently producing garbage.
            return Signals(pd.Series(FLAT, index=df.index, dtype="int8"))

        fast = ema(df["close"], fast_n)
        slow = ema(df["close"], slow_n)

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        # Desired position is a state, not just a crossing event.
        position[fast > slow] = LONG
        position[fast < slow] = SHORT
        position[fast.isna() | slow.isna()] = FLAT
        return Signals(position.astype("int8"))
