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
    """All trading frictions, expressed in basis points unless noted.

    Default fee rates follow the Bitget USDT-M futures standard (VIP0) schedule:
    maker 0.02% (2 bps) and taker 0.06% (6 bps), without the BGB fee discount.
    Both are plain parameters so a different tier or discount can be modelled.
    """

    taker_fee_bps: float = 6.0
    maker_fee_bps: float = 2.0
    use_maker_fee: bool = False
    slippage_bps: float = 5.0
    funding_enabled: bool = True
    # "fixed" is the historic constant slippage. "atr" scales with the prior
    # bar's ATR/price and "range" with the prior bar's high-low range/price.
    slippage_model: str = "fixed"
    slippage_atr_frac: float = 0.0
    slippage_range_frac: float = 0.0
    # Fallback funding rate when a perpetual frame has no ``funding_rate``
    # column. Positive means longs pay shorts. 0 keeps the historic behaviour
    # of zero funding; it is intended only for spot or legacy comparisons.
    funding_rate_8h_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.slippage_model not in {"fixed", "atr", "range"}:
            raise ValueError(
                f"slippage_model must be 'fixed', 'atr' or 'range', got {self.slippage_model!r}"
            )
        for name, value in (
            ("slippage_atr_frac", self.slippage_atr_frac),
            ("slippage_range_frac", self.slippage_range_frac),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(self.funding_rate_8h_bps):
            raise ValueError("funding_rate_8h_bps must be finite")

    @property
    def fee_rate(self) -> float:
        bps = self.maker_fee_bps if self.use_maker_fee else self.taker_fee_bps
        return bps / 10_000.0

    @property
    def slippage_rate(self) -> float:
        return self.slippage_bps / 10_000.0

    def fee_rate_for(self, *, maker: bool = False) -> float:
        """Per-leg fee rate; ``maker=True`` uses the maker schedule unless the
        global ``use_maker_fee`` override already selects maker fees."""
        bps = self.maker_fee_bps if (maker or self.use_maker_fee) else self.taker_fee_bps
        return bps / 10_000.0

    def entry_fee_rate(self, *, maker: bool = False) -> float:
        """Fee rate paid on the entry leg."""
        return self.fee_rate_for(maker=maker)

    def exit_fee_rate(self, *, maker: bool = False) -> float:
        """Fee rate paid on the exit leg."""
        return self.fee_rate_for(maker=maker)

    def entry_cost_rate(self) -> float:
        """Fee plus slippage paid to open a position, as a fraction of notional."""
        return self.fee_rate + self.slippage_rate

    def exit_cost_rate(self) -> float:
        return self.fee_rate + self.slippage_rate

    def round_trip_cost_rate(self) -> float:
        return self.entry_cost_rate() + self.exit_cost_rate()

    def slippage_rate_at(
        self,
        *,
        price: float,
        atr: float | None = None,
        high: float | None = None,
        low: float | None = None,
    ) -> float:
        """Adverse slippage rate for a bar, from data known before that bar."""
        if self.slippage_model == "fixed":
            return self.slippage_rate
        if price is None or not np.isfinite(price) or price <= 0:
            return self.slippage_rate
        if self.slippage_model == "atr":
            if atr is None or not np.isfinite(atr) or atr <= 0:
                return 0.0
            return max(0.0, self.slippage_atr_frac * float(atr) / float(price))
        if high is None or low is None or not np.isfinite(high) or not np.isfinite(low):
            return 0.0
        return max(0.0, self.slippage_range_frac * max(0.0, float(high) - float(low)) / float(price))

    def round_trip_cost_rate_at(
        self,
        *,
        price: float,
        atr: float | None = None,
        high: float | None = None,
        low: float | None = None,
        maker_entry: bool = False,
    ) -> float:
        """Estimated round-trip cost as a fraction of notional for a fill."""
        if not maker_entry and self.slippage_model == "fixed":
            return self.round_trip_cost_rate()
        entry_fee = self.fee_rate_for(maker=maker_entry)
        exit_fee = self.fee_rate_for(maker=False)
        entry_slip = (
            0.0
            if maker_entry
            else self.slippage_rate_at(price=price, atr=atr, high=high, low=low)
        )
        exit_slip = self.slippage_rate_at(price=price, atr=atr, high=high, low=low)
        return entry_fee + exit_fee + entry_slip + exit_slip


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
