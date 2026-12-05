"""Symbol catalog and background sync.

The critical guarantee: a symbol can only be added if the exchange listing
contains it. That check is what keeps an untrusted request from reaching the
filesystem with a made-up name.
"""

from __future__ import annotations

import json
import threading
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import pytest

from bot.data.catalog import (
    Catalog,
    CatalogEntry,
    catalog_path,
    get_catalog,
    is_stale,
    load_cached,
    refresh,
)
from bot.data.symbols import Market
from bot.web.sync_service import SyncService, build_service


def _entry(symbol="BTCUSDT", market="SPOT", asset="crypto", **kw) -> CatalogEntry:
    return CatalogEntry(
        symbol=symbol,
        market=market,
        asset_class=asset,
        base_coin=kw.get("base_coin", symbol.replace("USDT", "")),
        quote_coin="USDT",
        full_name=kw.get("full_name", ""),
        market_region=kw.get("market_region", ""),
        launch_ms=kw.get("launch_ms"),
        is_reality=kw.get("is_reality", False),
    )


def _write_catalog(data_root: Path, entries: list[CatalogEntry], fetched_at="") -> None:
    path = catalog_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"fetched_at": fetched_at, "entries": [e.as_row() for e in entries]}),
        encoding="utf-8",
    )


# ---------------------------------------------------------------- catalog


def test_catalog_find_is_exact_match_only() -> None:
    cat = Catalog(entries=[_entry("BTCUSDT"), _entry("ETHUSDT")])
    assert cat.find("SPOT", "BTCUSDT") is not None
    assert cat.find("SPOT", "btcusdt") is not None  # case-insensitive lookup
    assert cat.find("SPOT", "NOPEUSDT") is None
    # Same symbol on a different market is a different instrument.
    assert cat.find("USDT-FUTURES", "BTCUSDT") is None


def test_catalog_search_filters_by_class_and_market() -> None:
    cat = Catalog(
        entries=[
            _entry("BTCUSDT", asset="crypto"),
            _entry("RAAPLUSDT", asset="tokenised_stock", full_name="Apple Inc."),
            _entry("BTCUSDT", market="USDT-FUTURES", asset="crypto"),
        ]
    )
    stocks = cat.search(asset_class="tokenised_stock")
    assert [e.symbol for e in stocks] == ["RAAPLUSDT"]

    spot = cat.search(market="SPOT")
    assert len(spot) == 2

    by_name = cat.search(query="apple")
    assert [e.symbol for e in by_name] == ["RAAPLUSDT"]


def test_catalog_search_respects_limit() -> None:
    cat = Catalog(entries=[_entry(f"COIN{i}USDT") for i in range(50)])
    assert len(cat.search(limit=10)) == 10


def test_catalog_counts_group_by_market_and_class() -> None:
    cat = Catalog(
        entries=[
            _entry("BTCUSDT"),
            _entry("ETHUSDT"),
            _entry("RAAPLUSDT", asset="tokenised_stock"),
        ]
    )
    counts = cat.counts()
    assert counts["SPOT"]["crypto"] == 2
    assert counts["SPOT"]["tokenised_stock"] == 1


def test_catalog_round_trips_through_disk(tmp_path) -> None:
    data_root = tmp_path / "ohlcv"
    _write_catalog(data_root, [_entry("BTCUSDT")], fetched_at="2026-12-04T00:00:00+00:00")
    loaded = load_cached(data_root)
    assert loaded is not None
    assert loaded.find("SPOT", "BTCUSDT") is not None


def test_missing_catalog_returns_none(tmp_path) -> None:
    assert load_cached(tmp_path / "ohlcv") is None


def test_stale_detection(tmp_path) -> None:
    assert is_stale(Catalog(entries=[], fetched_at="")) is True
    assert is_stale(Catalog(entries=[], fetched_at="2026-01-01T00:00:00+00:00")) is True


def test_get_catalog_falls_back_to_cache_when_refresh_fails(tmp_path) -> None:
    data_root = tmp_path / "ohlcv"
    _write_catalog(data_root, [_entry("BTCUSDT")], fetched_at="")
    with patch("bot.data.catalog.refresh", side_effect=RuntimeError("network down")):
        cat = get_catalog(data_root, allow_refresh=True)
    assert cat.find("SPOT", "BTCUSDT") is not None


def test_refresh_writes_the_cache(tmp_path) -> None:
    data_root = tmp_path / "ohlcv"

    class FakeClient:
        def instruments(self, category):
            if category == "SPOT":
                return [
                    {
                        "symbol": "BTCUSDT",
                        "baseCoin": "BTC",
                        "quoteCoin": "USDT",
                        "instrumentType": "crypto",
                        "isReality": "no",
                        "status": "online",
                        "launchTime": "1532454360000",
                    }
                ]
            return []

        def close(self):
            pass

    cat = refresh(data_root, markets=[Market.SPOT], client=FakeClient())
    assert cat.find("SPOT", "BTCUSDT") is not None
    assert catalog_path(data_root).is_file()


def test_refresh_excludes_offline_and_non_usdt() -> None:
    import tempfile
    from pathlib import Path as _P

    tmp = _P(tempfile.mkdtemp())

    class FakeClient:
        def instruments(self, category):
            return [
                {
                    "symbol": "OKUSDT",
                    "baseCoin": "OK",
                    "quoteCoin": "USDT",
                    "instrumentType": "crypto",
                    "status": "online",
                },
                {
                    "symbol": "OFFUSDT",
                    "baseCoin": "OFF",
                    "quoteCoin": "USDT",
                    "instrumentType": "crypto",
                    "status": "offline",
                },
                {
                    "symbol": "BTCETH",
                    "baseCoin": "BTC",
                    "quoteCoin": "ETH",
                    "instrumentType": "crypto",
                    "status": "online",
                },
            ]

        def close(self):
            pass

    cat = refresh(tmp / "ohlcv", markets=[Market.SPOT], client=FakeClient())
    symbols = {e.symbol for e in cat.entries}
    assert "OKUSDT" in symbols
    assert "OFFUSDT" not in symbols
    assert "BTCETH" not in symbols


# ------------------------------------------------------------ allow-list


def test_enqueue_rejects_a_symbol_not_in_the_listing(tmp_path) -> None:
    """The catalog is the allow-list. This is the key security property."""
    data_root = tmp_path / "ohlcv"
    _write_catalog(data_root, [_entry("BTCUSDT")], fetched_at="2099-01-01T00:00:00+00:00")
    service = SyncService(data_root=data_root)
    with pytest.raises(ValueError, match="not in the exchange listing"):
        service.enqueue(market="SPOT", symbol="TOTALLYFAKE", timeframe="1D", backfill_days=30)


def test_enqueue_rejects_unknown_market_timeframe_and_days(tmp_path) -> None:
    data_root = tmp_path / "ohlcv"
    _write_catalog(data_root, [_entry("BTCUSDT")], fetched_at="2099-01-01T00:00:00+00:00")
    service = SyncService(data_root=data_root)

    with pytest.raises(ValueError, match="unsupported timeframe"):
        service.enqueue(market="SPOT", symbol="BTCUSDT", timeframe="7D", backfill_days=30)
    with pytest.raises(ValueError, match="unsupported market"):
        service.enqueue(market="MARGIN", symbol="BTCUSDT", timeframe="1D", backfill_days=30)
    with pytest.raises(ValueError, match="between"):
        service.enqueue(market="SPOT", symbol="BTCUSDT", timeframe="1D", backfill_days=0)


def test_enqueue_accepts_a_listed_symbol_and_does_not_run_it(tmp_path) -> None:
    data_root = tmp_path / "ohlcv"
    _write_catalog(data_root, [_entry("BTCUSDT")], fetched_at="2099-01-01T00:00:00+00:00")
    service = SyncService(data_root=data_root)
    # Patch the worker so nothing downloads during the test.
    with patch.object(service, "_ensure_worker"):
        job = service.enqueue(market="SPOT", symbol="BTCUSDT", timeframe="1D", backfill_days=30)
    assert job.status == "queued"
    assert job.symbol == "BTCUSDT"
    assert service.get(job.id) is not None


def test_queue_cap_is_enforced(tmp_path) -> None:
    import bot.web.sync_service as mod

    data_root = tmp_path / "ohlcv"
    _write_catalog(data_root, [_entry("BTCUSDT")], fetched_at="2099-01-01T00:00:00+00:00")
    service = SyncService(data_root=data_root)
    with patch.object(service, "_ensure_worker"), patch.object(mod, "MAX_QUEUE", 2):
        service.enqueue(market="SPOT", symbol="BTCUSDT", timeframe="1D", backfill_days=30)
        service.enqueue(market="SPOT", symbol="BTCUSDT", timeframe="1D", backfill_days=30)
        with pytest.raises(ValueError, match="queue is full"):
            service.enqueue(market="SPOT", symbol="BTCUSDT", timeframe="1D", backfill_days=30)


# --------------------------------------------------------------- HTTP API


@pytest.fixture
def server(tmp_path):
    from bot.web.server import serve

    data_root = tmp_path / "ohlcv"
    data_root.mkdir(parents=True, exist_ok=True)
    _write_catalog(
        data_root,
        [
            _entry("BTCUSDT"),
            _entry("RAAPLUSDT", asset="tokenised_stock", full_name="Apple Inc."),
        ],
        fetched_at="2099-01-01T00:00:00+00:00",
    )
    reports = tmp_path / "reports"
    reports.mkdir()

    srv = serve(
        state_factory=lambda: {
            "generated_at": "t",
            "counts": {},
            "strategies": [],
            "signals": [],
            "data": [],
            "reports": [],
            "validation": None,
            "status_counts": {},
        },
        reports_dir=reports,
        data_root=data_root,
        host="127.0.0.1",
        port=0,
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def _post(port: int, path: str, body: dict) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        payload = resp.read()
        try:
            return resp.status, json.loads(payload)
        except ValueError:
            return resp.status, {"raw": payload.decode("utf-8", "replace")}
    finally:
        conn.close()


def test_catalog_endpoint_returns_listing(server) -> None:
    status, data = _post(server, "/api/catalog", {"query": ""})
    assert status == 200
    assert data["total"] == 2
    assert any(e["symbol"] == "RAAPLUSDT" for e in data["entries"])
    apple = next(e for e in data["entries"] if e["symbol"] == "RAAPLUSDT")
    assert apple["asset_label"] == "Tokenised stock"


def test_catalog_endpoint_filters_tokenised_stocks(server) -> None:
    status, data = _post(server, "/api/catalog", {"asset_class": "tokenised_stock"})
    assert status == 200
    assert [e["symbol"] for e in data["entries"]] == ["RAAPLUSDT"]


def test_catalog_endpoint_rejects_bad_filters(server) -> None:
    status, data = _post(server, "/api/catalog", {"market": "MARGIN"})
    assert status == 400
    assert "unsupported market" in data["error"]


def test_catalog_lists_which_timeframes_are_already_local(server) -> None:
    status, data = _post(server, "/api/catalog", {"query": "BTC"})
    assert status == 200
    btc = data["entries"][0]
    assert "timeframes_local" in btc
    assert btc["timeframes_local"] == []  # nothing downloaded in this fixture


def test_sync_endpoint_refuses_unlisted_symbol(server) -> None:
    status, data = _post(
        server,
        "/api/sync",
        {"market": "SPOT", "symbol": "FAKECOIN", "timeframe": "1D", "backfill_days": 30},
    )
    assert status == 400
    assert "not in the exchange listing" in data["error"]


def test_get_sync_returns_job_list(server) -> None:
    conn = HTTPConnection("127.0.0.1", server, timeout=15)
    try:
        conn.request("GET", "/api/sync")
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == 200
        assert "jobs" in data and "pending" in data
    finally:
        conn.close()


def test_unknown_post_route_still_refused(server) -> None:
    status, _ = _post(server, "/api/delete-everything", {})
    assert status == 405


def test_build_service_is_singleton_per_data_root(tmp_path) -> None:
    a = build_service(tmp_path / "ohlcv")
    b = build_service(tmp_path / "ohlcv")
    assert a is b
    c = build_service(tmp_path / "other")
    assert c is not a
