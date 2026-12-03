"""Donchian / range breakout (long and short).

The channel is built from the prior n bars only (shifted), so a bar is never
compared against a channel that already contains its own extremes.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bot.features.indicators import donchian
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class DonchianBreakout(Strategy):
    name = "donchian_breakout"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (ParamSpec("channel", (10, 20, 40, 55)),)

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        n = int(self.params["channel"])
        upper, lower = donchian(df["high"], df["low"], n)
        close = df["close"].astype("float64")

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        # Breakout is a state: hold while price stays beyond the broken level.
        position[close > upper] = LONG
        position[close < lower] = SHORT
        position[upper.isna() | lower.isna()] = FLAT
        return Signals(position.astype("int8"))
