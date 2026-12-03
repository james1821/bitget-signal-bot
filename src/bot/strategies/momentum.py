"""Momentum with a volatility filter (long and short).

Momentum is the n-bar rate of change, normalised by ATR so the threshold is
comparable across symbols. Trades only fire when normalised volatility sits below
its own median, which avoids chasing momentum during chaotic expansions where
stops get hit before the move completes.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bot.features.indicators import atr, rolling_percentile
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class MomentumVolFilter(Strategy):
    name = "momentum_vol"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("mom_n", (10, 20, 40)),
            ParamSpec("threshold_atr", (0.5, 1.0, 1.5)),
            ParamSpec("vol_cap_pct", (0.5, 0.7)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        n = int(self.params["mom_n"])
        threshold = float(self.params["threshold_atr"])
        vol_cap = float(self.params["vol_cap_pct"])

        close = df["close"].astype("float64")
        atr_abs = atr(df["high"], df["low"], close, (risk or RiskParams()).atr_n)
        momentum = (close - close.shift(n)) / atr_abs

        atr_pct = atr_abs / close
        vol_rank = rolling_percentile(atr_pct, max(n * 3, 100))
        calm = vol_rank <= vol_cap

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        position[(momentum > threshold) & calm] = LONG
        position[(momentum < -threshold) & calm] = SHORT
        position[momentum.isna() | vol_rank.isna()] = FLAT
        return Signals(position.astype("int8"))
