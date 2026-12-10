"""Five additional strategy families, each a distinct mechanism.

Why these five and not more of the same: each one loses money for a different
reason, so combining them or toggling them across regimes is meaningful.

- supertrend      trend, but exits via a ratcheted ATR trailing stop rather than
                  a fixed target. Different failure mode from an EMA cross.
- adx_trend       only trades when directional strength is high. Filters chop
                  explicitly rather than implicitly through a slow average.
- keltner_channel ATR bands instead of Bollinger's standard deviation, so it
                  responds to range expansion rather than dispersion.
- zscore_reversion Bollinger's cousin with explicit standardisation, which makes
                  the threshold comparable across symbols.
- macd_momentum   momentum on smoothing differences, faster than an EMA cross.

Published caveat, stated plainly because it matters: a 2024 study of Supertrend
across five assets found the default parameters LOST money overall (-1.16%), and
Bayesian optimisation made one asset worse (-28%). These families are included
because they are well-specified and distinct, not because they are known to work.
The gate decides that on real data.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from bot.features.advanced import adx, keltner, macd, supertrend, zscore
from bot.features.indicators import ema
from bot.features.regimes import BEAR, BULL, label_regimes
from bot.strategies.base import FLAT, LONG, SHORT, ParamSpec, RiskParams, Signals, Strategy


class Supertrend(Strategy):
    name = "supertrend"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("period", (7, 10, 14, 20)),
            ParamSpec("multiplier", (2, 3, 4)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        _line, trend = supertrend(
            df["high"],
            df["low"],
            df["close"],
            period=int(self.params["period"]),
            multiplier=float(self.params["multiplier"]),
        )
        position = pd.Series(FLAT, index=df.index, dtype="int8")
        position[trend > 0] = LONG
        position[trend < 0] = SHORT
        return Signals(position.astype("int8"))


class AdxTrend(Strategy):
    name = "adx_trend"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("adx_n", (14, 20)),
            ParamSpec("threshold", (20, 25, 30)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        adx_values, plus_di, minus_di = adx(
            df["high"], df["low"], df["close"], period=int(self.params["adx_n"])
        )
        strong = adx_values >= float(self.params["threshold"])

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        # Direction from the DI pair, gated on directional strength.
        position[strong & (plus_di > minus_di)] = LONG
        position[strong & (minus_di > plus_di)] = SHORT
        position[adx_values.isna()] = FLAT
        return Signals(position.astype("int8"))


class KeltnerChannel(Strategy):
    name = "keltner"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("period", (20, 40)),
            ParamSpec("multiplier", (1.5, 2.0, 2.5)),
            ParamSpec("mode", (0, 1)),  # 0 = breakout, 1 = reversion
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        centre, upper, lower = keltner(
            df["high"],
            df["low"],
            df["close"],
            period=int(self.params["period"]),
            multiplier=float(self.params["multiplier"]),
        )
        close = df["close"].astype("float64")
        position = pd.Series(FLAT, index=df.index, dtype="int8")

        if int(self.params["mode"]) == 0:
            # Breakout: close beyond the band continues.
            position[close > upper] = LONG
            position[close < lower] = SHORT
        else:
            # Reversion: close beyond the band fades back to the centre.
            position[close < lower] = LONG
            position[close > upper] = SHORT

        position[centre.isna()] = FLAT
        return Signals(position.astype("int8"))


class ZScoreReversion(Strategy):
    name = "zscore_reversion"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("period", (20, 40, 60)),
            ParamSpec("entry_z", (1.5, 2.0, 2.5)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        values = zscore(df["close"], int(self.params["period"]))
        entry = float(self.params["entry_z"])

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        position[values <= -entry] = LONG
        position[values >= entry] = SHORT
        position[values.isna()] = FLAT
        return Signals(position.astype("int8"))


class MacdMomentum(Strategy):
    name = "macd_momentum"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("fast", (8, 12)),
            ParamSpec("slow", (21, 26, 34)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        fast = int(self.params["fast"])
        slow = int(self.params["slow"])
        if fast >= slow:
            return Signals(pd.Series(FLAT, index=df.index, dtype="int8"))

        line, signal_line, _hist = macd(df["close"], fast=fast, slow=slow)
        position = pd.Series(FLAT, index=df.index, dtype="int8")
        # State-based on the MACD/signal relationship, like the EMA cross.
        position[line > signal_line] = LONG
        position[line < signal_line] = SHORT
        position[line.isna() | signal_line.isna()] = FLAT
        return Signals(position.astype("int8"))


class RegimeTrend(Strategy):
    name = "regime_trend"

    @classmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        return (
            ParamSpec("fast", (8, 12, 20)),
            ParamSpec("slow", (21, 34, 55)),
            ParamSpec("trend_n", (100, 200)),
            ParamSpec("slope_n", (20,)),
        )

    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        self.validate_frame(df)
        fast_n = int(self.params["fast"])
        slow_n = int(self.params["slow"])
        if fast_n >= slow_n:
            return Signals(pd.Series(FLAT, index=df.index, dtype="int8"))

        fast = ema(df["close"], fast_n)
        slow = ema(df["close"], slow_n)
        regimes = label_regimes(
            df,
            trend_n=int(self.params["trend_n"]),
            slope_n=int(self.params["slope_n"]),
        )

        position = pd.Series(FLAT, index=df.index, dtype="int8")
        # Direction from the EMA cross, but only in a detected trend regime.
        # Sideways (including the warm-up, where the label defaults to it)
        # stays flat -- that is the filter this strategy exists to add.
        position[(fast > slow) & (regimes == BULL)] = LONG
        position[(fast < slow) & (regimes == BEAR)] = SHORT
        position[fast.isna() | slow.isna()] = FLAT
        return Signals(position.astype("int8"))
