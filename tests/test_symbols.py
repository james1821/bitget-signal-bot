"""Symbol discovery and classification tests.

These encode the rule that tokenised-stock coverage is *discovered* from the
exchange's own fields, never assumed.
"""

from __future__ import annotations

from bot.data.symbols import (
    AssetClass,
    Market,
    classify,
    discover,
    filter_instruments,
    parse_instrument,
)


class FakeClient:
    def __init__(self, payloads: dict[str, list[dict]]) -> None:
        self.payloads = payloads
        self.calls: list[str] = []

    def instruments(self, category: str) -> list[dict]:
        self.calls.append(category)
        return self.payloads.get(category, [])


REALITY_RAW = {
    "symbol": "RCVCOUSDT",
    "category": "SPOT",
    "baseCoin": "rCVCO",
    "quoteCoin": "USDT",
    "symbolType": "stock",
    "instrumentType": "stock",
    "fullName": "Cavco Industries, Inc.",
    "marketRegion": "US",
    "isin": "US1495681074",
    "isReality": "yes",
    "status": "online",
    "launchTime": "1792464966709",
}

CRYPTO_RAW = {
    "symbol": "BTCUSDT",
    "category": "SPOT",
    "baseCoin": "BTC",
    "quoteCoin": "USDT",
    "symbolType": "crypto",
    "instrumentType": "crypto",
    "isReality": "no",
    "status": "online",
    "launchTime": "1532454360000",
}

PERP_RAW = {
    "symbol": "BTCUSDT",
    "category": "USDT-FUTURES",
    "baseCoin": "BTC",
    "quoteCoin": "USDT",
    "symbolType": "crypto",
    "instrumentType": "crypto",
    "isRwa": "NO",
    "type": "perpetual",
    "status": "online",
    "launchTime": "0",
    "fundInterval": "8",
}

ETF_RAW = {
    "symbol": "RSPYUSDT",
    "category": "SPOT",
    "baseCoin": "rSPY",
    "quoteCoin": "USDT",
    "instrumentType": "etf",
    "isReality": "yes",
    "status": "online",
}


def test_reality_symbol_is_classified_as_tokenised_stock() -> None:
    inst = parse_instrument(REALITY_RAW, Market.SPOT)
    assert inst.asset_class is AssetClass.TOKENISED_STOCK
    assert inst.is_reality is True
    assert inst.is_tokenised_stock is True
    assert inst.market_region == "US"
    assert inst.launch_ms == 1792464966709


def test_crypto_symbol_is_not_mistaken_for_a_stock() -> None:
    inst = parse_instrument(CRYPTO_RAW, Market.SPOT)
    assert inst.asset_class is AssetClass.CRYPTO
    assert inst.is_tokenised_stock is False


def test_etf_classification() -> None:
    inst = parse_instrument(ETF_RAW, Market.SPOT)
    assert inst.asset_class is AssetClass.ETF


def test_launch_time_sentinels_are_treated_as_missing() -> None:
    """Bitget returns '0' and '-1' as "not configured" sentinels."""
    assert parse_instrument(PERP_RAW, Market.USDT_FUTURES).launch_ms is None
    raw = dict(CRYPTO_RAW, launchTime="-1")
    assert parse_instrument(raw, Market.SPOT).launch_ms is None


def test_same_symbol_on_spot_and_perp_is_kept_separately() -> None:
    client = FakeClient({"SPOT": [CRYPTO_RAW], "USDT-FUTURES": [PERP_RAW]})
    found = discover(client, [Market.SPOT, Market.USDT_FUTURES])
    assert len(found) == 2
    assert {i.market for i in found} == {Market.SPOT, Market.USDT_FUTURES}
    assert client.calls == ["SPOT", "USDT-FUTURES"]


def test_duplicate_symbol_within_a_market_is_deduplicated() -> None:
    client = FakeClient({"SPOT": [CRYPTO_RAW, CRYPTO_RAW]})
    assert len(discover(client, [Market.SPOT])) == 1


def test_filter_by_asset_class_excludes_crypto() -> None:
    symbols = [
        parse_instrument(CRYPTO_RAW, Market.SPOT),
        parse_instrument(REALITY_RAW, Market.SPOT),
    ]
    stocks = filter_instruments(symbols, asset_classes={AssetClass.TOKENISED_STOCK})
    assert [s.symbol for s in stocks] == ["RCVCOUSDT"]


def test_offline_instruments_are_filtered_out() -> None:
    offline = dict(CRYPTO_RAW, status="offline")
    symbols = [parse_instrument(offline, Market.SPOT)]
    assert filter_instruments(symbols) == []
    assert len(filter_instruments(symbols, only_tradable=False)) == 1


def test_classify_reality_flag_wins_over_instrument_type() -> None:
    assert classify("crypto", True) is AssetClass.TOKENISED_STOCK
    assert classify("", True) is AssetClass.TOKENISED_STOCK


def test_instrument_row_is_serialisable() -> None:
    row = parse_instrument(REALITY_RAW, Market.SPOT).as_row()
    assert row["asset_class"] == "tokenised_stock"
    assert isinstance(row["market"], str)


def test_unknown_instrument_type_falls_back_to_other() -> None:
    assert classify("warrant", False) is AssetClass.OTHER
