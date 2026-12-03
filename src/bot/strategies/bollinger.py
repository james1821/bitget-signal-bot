"""Bollinger band squeeze / reversion (long and short).

Two behaviours, one strategy:

* Reversion (default): fade a close outside the band, expecting a move back to
  the mean. This is the classic mean-reversion use.
* Squeeze breakout: when band width compresses into a low percentile and price
  closes above the upper band, trade the expansion.

Both directions are implemented. The squeeze mode is only armed when width is
below ``squeeze_pct`` so it does not fire constantly.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bot.features.indicators import bollinger, rolling_percentile
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class BollingerReversion(Strategy):
    name = "bollinger"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("bb_n", (20, 40)),
            ParamSpec("k", (1.5, 2.0, 2.5)),
            ParamSpec("squeeze_pct", (0.0, 0.2, 0.4)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        n = int(self.params["bb_n"])
        k = float(self.params["k"])
        squeeze_pct = float(self.params["squeeze_pct"])

        mid, upper, lower, width = bollinger(df["close"], n, k)
        close = df["close"].astype("float64")
        position = pd.Series(FLAT, index=df.index, dtype="int8")

        if squeeze_pct > 0:
            width_rank = rolling_percentile(width, max(n, 50))
            squeezed = width_rank <= squeeze_pct
            position[(close > upper) & squeezed] = LONG
            position[(close < lower) & squeezed] = SHORT
        else:
            position[close < lower] = LONG
            position[close > upper] = SHORT

        position[mid.isna()] = FLAT
        return Signals(position.astype("int8"))
