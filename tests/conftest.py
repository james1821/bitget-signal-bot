"""Shared fixtures. Network is never used in tests."""

from __future__ import annotations

import pytest

from bot.data.symbols import AssetClass, Instrument, Market

DAY_MS = 86_400_000
# 2024-01-01T00:00:00Z
BASE_TS = 1_704_067_200_000


@pytest.fixture
def crypto_spot() -> Instrument:
    return Instrument(
        symbol="BTCUSDT",
        market=Market.SPOT,
        base_coin="BTC",
        quote_coin="USDT",
        asset_class=AssetClass.CRYPTO,
        instrument_type="crypto",
        status="online",
        launch_ms=1_532_454_360_000,
    )


@pytest.fixture
def reality_stock() -> Instrument:
    return Instrument(
        symbol="RCVCOUSDT",
        market=Market.SPOT,
        base_coin="rCVCO",
        quote_coin="USDT",
        asset_class=AssetClass.TOKENISED_STOCK,
        instrument_type="stock",
        status="online",
        launch_ms=1_792_464_966_709,
        full_name="Cavco Industries, Inc.",
        market_region="US",
        is_reality=True,
    )


def make_bars(count: int, *, interval_ms: int = DAY_MS, start_ms: int = BASE_TS) -> list[list[str]]:
    """Deterministic, well-formed ascending candle rows."""
    rows: list[list[str]] = []
    price = 100.0
    for i in range(count):
        open_ = price
        close = open_ * 1.01
        high = close * 1.005
        low = open_ * 0.995
        rows.append(
            [
                str(start_ms + i * interval_ms),
                f"{open_:.4f}",
                f"{high:.4f}",
                f"{low:.4f}",
                f"{close:.4f}",
                "1000.0",
                "100000.0",
            ]
        )
        price = close
    return rows
