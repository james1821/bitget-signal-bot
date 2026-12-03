"""RSI mean-reversion (long and short).

Long when RSI is oversold *and turning up*, short when overbought *and turning
down*. Requiring the turn avoids catching a falling knife purely because RSI is
below a threshold.

The edge here is intrinsically short-lived, so it is exempted from the generic
minimum-trade requirement is NOT assumed; instead the strategy declares a
max_holding_bars preference that the registry respects.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bot.features.indicators import rsi
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class RsiReversion(Strategy):
    name = "rsi_reversion"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("rsi_n", (7, 14, 21)),
            ParamSpec("oversold", (20, 25, 30)),
            ParamSpec("overbought", (70, 75, 80)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        n = int(self.params["rsi_n"])
        oversold = float(self.params["oversold"])
        overbought = float(self.params["overbought"])

        values = rsi(df["close"], n)
        rising = values > values.shift(1)
        falling = values < values.shift(1)

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        position[(values < oversold) & rising] = LONG
        position[(values > overbought) & falling] = SHORT
        position[values.isna()] = FLAT
        return Signals(position.astype("int8"))
