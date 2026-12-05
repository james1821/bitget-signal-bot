"""Symbol catalog: what Bitget offers, cached locally.

The exchange listing is the allow-list. A user may only add a symbol that appears
here, which is what stops a request from inventing a symbol name and reaching the
filesystem with it.

The catalog is a network read, so it is cached to disk and served from cache by
default. Refreshing is explicit and rate-limited by the existing client.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bot.data.client import BitgetClient
from bot.data.symbols import AssetClass, Instrument, Market, discover

logger = logging.getLogger(__name__)

CATALOG_NAME = "catalog.json"
CACHE_TTL_HOURS = 12


@dataclass(slots=True)
class CatalogEntry:
    symbol: str
    market: str
    asset_class: str
    base_coin: str
    quote_coin: str
    full_name: str = ""
    market_region: str = ""
    launch_ms: int | None = None
    is_reality: bool = False

    def as_row(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "market": self.market,
            "asset_class": self.asset_class,
            "base_coin": self.base_coin,
            "quote_coin": self.quote_coin,
            "full_name": self.full_name,
            "market_region": self.market_region,
            "launch_ms": self.launch_ms,
            "is_reality": self.is_reality,
        }


@dataclass(slots=True)
class Catalog:
    entries: list[CatalogEntry] = field(default_factory=list)
    fetched_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"fetched_at": self.fetched_at, "entries": [e.as_row() for e in self.entries]}

    # ------------------------------------------------------------------ query

    def find(self, market: str, symbol: str) -> CatalogEntry | None:
        """Exact lookup. Used as the allow-list check before any sync."""
        symbol = symbol.upper()
        for entry in self.entries:
            if entry.market == market and entry.symbol == symbol:
                return entry
        return None

    def search(
        self,
        *,
        query: str = "",
        market: str | None = None,
        asset_class: str | None = None,
        limit: int = 200,
    ) -> list[CatalogEntry]:
        q = query.strip().upper()
        out: list[CatalogEntry] = []
        for entry in self.entries:
            if market and entry.market != market:
                continue
            if asset_class and entry.asset_class != asset_class:
                continue
            if q and q not in entry.symbol and q not in entry.full_name.upper():
                continue
            out.append(entry)
            if len(out) >= limit:
                break
        return out

    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for entry in self.entries:
            out.setdefault(entry.market, {})
            out[entry.market][entry.asset_class] = out[entry.market].get(entry.asset_class, 0) + 1
        return out


def catalog_path(data_root: Path) -> Path:
    return Path(data_root).parent / CATALOG_NAME


def _entry_from_instrument(inst: Instrument) -> CatalogEntry:
    return CatalogEntry(
        symbol=inst.symbol,
        market=inst.market.value,
        asset_class=inst.asset_class.value,
        base_coin=inst.base_coin,
        quote_coin=inst.quote_coin,
        full_name=inst.full_name,
        market_region=inst.market_region,
        launch_ms=inst.launch_ms,
        is_reality=inst.is_reality,
    )


def load_cached(data_root: Path) -> Catalog | None:
    path = catalog_path(data_root)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entries = [CatalogEntry(**row) for row in payload.get("entries", [])]
    return Catalog(entries=entries, fetched_at=str(payload.get("fetched_at", "")))


def is_stale(catalog: Catalog) -> bool:
    if not catalog.fetched_at:
        return True
    try:
        stamp = datetime.fromisoformat(catalog.fetched_at)
    except ValueError:
        return True
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    age_hours = (datetime.now(UTC) - stamp).total_seconds() / 3600
    return age_hours > CACHE_TTL_HOURS


def refresh(
    data_root: Path,
    *,
    markets: list[Market] | None = None,
    client: BitgetClient | None = None,
) -> Catalog:
    """Fetch the listing from Bitget and cache it. Best-effort on failure."""
    markets = markets or [Market.SPOT, Market.USDT_FUTURES]
    owns_client = client is None
    client = client or BitgetClient(max_per_second=6.0)
    try:
        instruments = discover(client, markets)
    finally:
        if owns_client:
            client.close()

    # Only online instruments with a real quote coin are usable.
    usable = [
        inst
        for inst in instruments
        if inst.status == "online" and inst.quote_coin in {"USDT", "USDC"}
    ]
    entries = [_entry_from_instrument(inst) for inst in usable]
    entries.sort(key=lambda e: (e.market, e.symbol))
    catalog = Catalog(entries=entries, fetched_at=datetime.now(UTC).isoformat())

    path = catalog_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(catalog.as_dict()), encoding="utf-8")
    tmp.replace(path)
    logger.info("catalog refreshed: %d instruments -> %s", len(entries), path)
    return catalog


def get_catalog(data_root: Path, *, allow_refresh: bool = True, force: bool = False) -> Catalog:
    """Cached catalog, refreshed if missing, stale, or forced."""
    cached = load_cached(data_root)
    if cached is not None and not force and not is_stale(cached):
        return cached
    if not allow_refresh:
        return cached or Catalog()
    try:
        return refresh(data_root)
    except Exception as exc:
        logger.warning("catalog refresh failed (%s); using cache", exc)
        return cached or Catalog()


ASSET_CLASS_LABELS = {
    AssetClass.CRYPTO.value: "Crypto",
    AssetClass.TOKENISED_STOCK.value: "Tokenised stock",
    AssetClass.ETF.value: "ETF",
    AssetClass.COMMODITY.value: "Commodity",
    AssetClass.OTHER.value: "Other",
}
