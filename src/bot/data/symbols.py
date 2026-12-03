"""Symbol discovery and classification.

Tokenised-stock coverage is discovered at runtime from the instruments endpoint
rather than hardcoded, because the tradable rtoken list changes without notice.
Classification uses only documented instrument fields:

    isReality       "yes" for Reality tokenised-stock spot pairs
    instrumentType  metal | energy | stock | etf | crypto
    marketRegion    US | CN | HK | KR | JP  (traditional-finance pairs)
    isRwa           YES/NO  (contracts only)
    launchTime      Unix ms listing timestamp
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Market(str, Enum):
    SPOT = "SPOT"
    USDT_FUTURES = "USDT-FUTURES"
    COIN_FUTURES = "COIN-FUTURES"
    USDC_FUTURES = "USDC-FUTURES"

    @property
    def is_perp(self) -> bool:
        return self is not Market.SPOT


class AssetClass(str, Enum):
    CRYPTO = "crypto"
    TOKENISED_STOCK = "tokenised_stock"
    ETF = "etf"
    COMMODITY = "commodity"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Instrument:
    symbol: str
    market: Market
    base_coin: str
    quote_coin: str
    asset_class: AssetClass
    instrument_type: str
    status: str
    launch_ms: int | None
    full_name: str = ""
    market_region: str = ""
    is_reality: bool = False
    extra: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def is_tradable(self) -> bool:
        return self.status == "online"

    @property
    def is_tokenised_stock(self) -> bool:
        return self.asset_class is AssetClass.TOKENISED_STOCK

    def as_row(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "market": self.market.value,
            "base_coin": self.base_coin,
            "quote_coin": self.quote_coin,
            "asset_class": self.asset_class.value,
            "instrument_type": self.instrument_type,
            "status": self.status,
            "launch_ms": self.launch_ms,
            "full_name": self.full_name,
            "market_region": self.market_region,
            "is_reality": self.is_reality,
        }


def _as_int(value: Any) -> int | None:
    """Parse an optional numeric string; Bitget uses '', '-1' and '0' as sentinels."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = int(text)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def classify(instrument_type: str, is_reality: bool) -> AssetClass:
    """Map an instrument to an asset class.

    Ordering matters: live data shows every ``instrumentType == "etf"`` spot pair
    is also ``isReality == yes``, so the ETF check must come before the blanket
    reality check or ETFs are reported as stocks. ETFs still carry
    ``is_reality = True`` on the Instrument, so the short-history caveat is kept.
    """
    kind = (instrument_type or "").strip().lower()
    if kind == "etf":
        return AssetClass.ETF
    if is_reality or kind == "stock":
        return AssetClass.TOKENISED_STOCK
    if kind in {"metal", "energy", "commodity"}:
        return AssetClass.COMMODITY
    if kind == "crypto":
        return AssetClass.CRYPTO
    return AssetClass.OTHER


def parse_instrument(raw: dict[str, Any], market: Market) -> Instrument:
    """Map one raw instruments-endpoint record to an Instrument."""
    is_reality = str(raw.get("isReality", "")).strip().lower() == "yes"
    instrument_type = str(raw.get("instrumentType") or raw.get("symbolType") or "")
    return Instrument(
        symbol=str(raw["symbol"]),
        market=market,
        base_coin=str(raw.get("baseCoin") or ""),
        quote_coin=str(raw.get("quoteCoin") or ""),
        asset_class=classify(instrument_type, is_reality),
        instrument_type=instrument_type,
        status=str(raw.get("status") or ""),
        launch_ms=_as_int(raw.get("launchTime")),
        full_name=str(raw.get("fullName") or ""),
        market_region=str(raw.get("marketRegion") or ""),
        is_reality=is_reality,
        extra={"raw": raw},
    )


def discover(client: Any, markets: list[Market]) -> list[Instrument]:
    """Fetch and classify instruments across markets.

    Duplicates across markets are intentionally kept: SPOT and USDT-FUTURES
    BTCUSDT are distinct data series and are stored under separate paths.
    """
    seen: set[tuple[Market, str]] = set()
    out: list[Instrument] = []
    for market in markets:
        for raw in client.instruments(market.value):
            inst = parse_instrument(raw, market)
            key = (inst.market, inst.symbol)
            if key in seen:
                continue
            seen.add(key)
            out.append(inst)
    return out


def filter_instruments(
    instruments: list[Instrument],
    *,
    asset_classes: set[AssetClass] | None = None,
    only_tradable: bool = True,
    quotes: set[str] | None = None,
) -> list[Instrument]:
    result = []
    for inst in instruments:
        if only_tradable and not inst.is_tradable:
            continue
        if asset_classes is not None and inst.asset_class not in asset_classes:
            continue
        if quotes is not None and inst.quote_coin not in quotes:
            continue
        result.append(inst)
    return result
