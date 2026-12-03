"""Shared fixtures. Network is never used in tests."""

from __future__ import annotations

import pandas as pd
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


def make_frame(
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
    interval_ms: int = DAY_MS,
    start_ms: int = BASE_TS,
    funding_rate: float | None = None,
) -> pd.DataFrame:
    """Build a price frame from a close series with explicit overrides.

    Defaults give a flat bar (open=close, high=close, low=close), which makes
    engine tests assert exact fill prices.
    """
    n = len(closes)
    open_series = opens if opens is not None else list(closes)
    high_series = highs if highs is not None else list(closes)
    low_series = lows if lows is not None else list(closes)
    frame = pd.DataFrame(
        {
            "ts": [start_ms + i * interval_ms for i in range(n)],
            "open": [float(v) for v in open_series],
            "high": [float(v) for v in high_series],
            "low": [float(v) for v in low_series],
            "close": [float(v) for v in closes],
            "volume": [1000.0] * n,
            "turnover": [100000.0] * n,
        }
    )
    if funding_rate is not None:
        frame["funding_rate"] = [float(funding_rate)] * n
    return frame


def flat_signals(n: int, mapping: dict[int, int] | None = None):
    """A Signals object with explicit per-bar desired positions."""
    from bot.strategies.base import Signals

    values = [0] * n
    for index, value in (mapping or {}).items():
        values[index] = value
    return Signals(pd.Series(values, dtype="int8"))


def atr_bars(
    prices: list[float],
    *,
    range_width: float = 1.0,
    interval_ms: int = DAY_MS,
    start_ms: int = BASE_TS,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    funding_rate: float | None = None,
) -> pd.DataFrame:
    """Bars whose ATR is exactly ``range_width``.

    Each bar spans [p - w/2, p + w/2] and opens at ``p``, so with ``atr_n=1`` the
    true range is exactly ``w``. Engine tests use this to assert exact stop and
    target prices instead of relying on incidental volatility.

    Any of ``opens``/``highs``/``lows`` can still be overridden per bar to
    construct specific events (a stop pierce, a gap, a wide bar).
    """
    half = range_width / 2.0
    open_series = opens if opens is not None else list(prices)
    high_series = highs if highs is not None else [p + half for p in prices]
    low_series = lows if lows is not None else [p - half for p in prices]
    return make_frame(
        [float(p) for p in prices],
        opens=open_series,
        highs=high_series,
        lows=low_series,
        interval_ms=interval_ms,
        start_ms=start_ms,
        funding_rate=funding_rate,
    )
