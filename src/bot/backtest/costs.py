"""Cost model. Costs are always on; there is no frictionless mode.

Fees, slippage and funding are applied explicitly and independently so each can
be tested and reported separately in the metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Costs:
    """All trading frictions, expressed in basis points unless noted."""

    taker_fee_bps: float = 6.0
    maker_fee_bps: float = 2.0
    use_maker_fee: bool = False
    slippage_bps: float = 5.0
    funding_enabled: bool = True

    @property
    def fee_rate(self) -> float:
        bps = self.maker_fee_bps if self.use_maker_fee else self.taker_fee_bps
        return bps / 10_000.0

    @property
    def slippage_rate(self) -> float:
        return self.slippage_bps / 10_000.0

    def entry_cost_rate(self) -> float:
        """Fee plus slippage paid to open a position, as a fraction of notional."""
        return self.fee_rate + self.slippage_rate

    def exit_cost_rate(self) -> float:
        return self.fee_rate + self.slippage_rate

    def round_trip_cost_rate(self) -> float:
        return self.entry_cost_rate() + self.exit_cost_rate()


def apply_slippage(price: float, side: int, *, opening: bool, slippage_rate: float) -> float:
    """Adverse slippage always works against the trade.

    Opening a long fills slightly above the reference price; closing a long fills
    slightly below. Shorts mirror this.
    """
    adverse = 1 if (side > 0) == opening else -1
    return price * (1.0 + adverse * slippage_rate)


def funding_pnl(
    notional: float, side: int, funding_rates: np.ndarray, *, enabled: bool = True
) -> float:
    """Funding paid (negative) or received (positive) while a position is open.

    A long pays when the rate is positive, so its cash flow is ``-notional*rate``.
    A short receives the opposite. Funding is charged per settlement, not per bar.
    """
    if not enabled or funding_rates.size == 0:
        return 0.0
    total_rate = float(np.sum(funding_rates))
    return -side * notional * total_rate


def funding_series(df: pd.DataFrame) -> pd.Series:
    """Per-bar funding rate, summing settlements that fall inside each bar.

    The public API only retains 90 days of funding history, so for older bars
    this is simply zero. That understates cost on multi-year perp backtests and
    is disclosed wherever funding-adjusted results are reported.
    """
    if "funding_rate" not in df.columns:
        return pd.Series(0.0, index=df.index, dtype="float64")
    return df["funding_rate"].fillna(0.0).astype("float64")
