"""Read-only dashboard: state building, templating and HTTP security.

The security tests matter more than the rendering ones. A dashboard that can be
made to serve arbitrary files, or that accepts a POST, is a liability: it sits on
the same machine as the registry and the API credentials live in .env.
"""

from __future__ import annotations

import json
import threading
from datetime import timedelta
from http.client import HTTPConnection
from pathlib import Path

import pytest

from bot.data import storage
from bot.gate.models import ValidatedStrategy, session_scope, utcnow
from bot.gate.registry import Registry
from bot.strategies import COMBOS, STRATEGIES
from bot.web import template
from bot.web.server import serve
from bot.web.state import build_state, coverage
from conftest import make_frame


def _seed_registry(url: str, *, status: str = "fail") -> None:
    now = utcnow()
    registry = Registry(url=url)
    with session_scope(registry.engine) as session:
        session.add(
            ValidatedStrategy(
                market="SPOT",
                symbol="BTCUSDT",
                timeframe="1D",
                strategy="ema_cross",
                params_json='{"fast": 8, "slow": 21}',
                fingerprint=f"SPOT|BTCUSDT|1D|ema_cross|{status}",
                status=status,
                os_trades=79,
                win_rate=0.405,
                win_rate_lower=0.304,
                win_rate_upper=0.515,
                expectancy_r=0.098,
                profit_factor=1.26,
                profit_factor_lower=0.721,
                max_drawdown_pct=5.36,
                deflated_sharpe=0.01,
                regimes_positive=2,
                current_regime="bear",
                trials=632,
                history_days=3053.0,
                stop_atr=2.0,
                take_profit_atr=4.0,
                max_holding_bars=48,
                atr_n=14,
                validated_at=now,
                valid_until=now + timedelta(days=14),
                notes="os_trades=79",
            )
        )


def _seed_data(root: Path) -> None:
    frame = make_frame(
        list(range(100, 160)),
        highs=[c + 1 for c in range(100, 160)],
        lows=[c - 1 for c in range(100, 160)],
    )
    storage.write_frame(storage.store_path(root, "SPOT", "BTCUSDT", "1D"), frame)


def _seed_reports(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SPOT_BTCUSDT_1D.html").write_text("<html>report</html>", encoding="utf-8")
    (directory / "SPOT_BTCUSDT_1D_summary.csv").write_text(
        "metric,value\nOOS trades,79\nDeflated Sharpe,0.010\n", encoding="utf-8"
    )
    (directory / "SPOT_BTCUSDT_1D_trades.csv").write_text(
        "r_multiple\n2.0\n-1.0\n1.5\n", encoding="utf-8"
    )
    # A file the dashboard must never serve.
    (directory / "secret.env").write_text("TELEGRAM_BOT_TOKEN=abc", encoding="utf-8")


# ------------------------------------------------------------------- state


def test_state_reports_counts_and_strategies(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'reg.sqlite'}"
    _seed_registry(url)
    data_root = tmp_path / "ohlcv"
    _seed_data(data_root)
    reports = tmp_path / "reports"
    _seed_reports(reports)

    state = build_state(registry_url=url, data_root=data_root, reports_dir=reports)
    assert state["counts"]["total"] == 1
    assert state["counts"]["live"] == 0, "status=fail must never be live"
    assert state["strategies"][0]["symbol"] == "BTCUSDT"
    assert state["counts"]["series"] == 1
    assert state["counts"]["bars"] == 60
    # The tester's dropdown is rebuilt from these lists on every render, so a
    # state missing them produces an empty strategy select after a refresh.
    assert state["strategy_names"] == list(STRATEGIES)
    assert state["strategy_combos"] == [f"combo:{name}" for name in COMBOS]


def test_state_includes_latest_validation_metrics(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'reg.sqlite'}"
    registry = Registry(url=url)
    registry.engine.dispose()
    reports = tmp_path / "reports"
    _seed_reports(reports)

    state = build_state(registry_url=url, data_root=tmp_path / "ohlcv", reports_dir=reports)
    assert state["validation"] is not None
    assert state["validation"]["metrics"]["OOS trades"] == "79"
    assert state["validation"]["equity"] == pytest.approx([2.0, 1.0, 2.5])


def test_state_survives_missing_directories(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'fresh.sqlite'}"
    state = build_state(
        registry_url=url, data_root=tmp_path / "nope", reports_dir=tmp_path / "noreports"
    )
    assert state["strategies"] == []
    assert state["data"] == []
    assert state["validation"] is None


def test_coverage_marks_session_based_instruments(tmp_path) -> None:
    root = tmp_path / "ohlcv"
    _seed_data(root)
    # Manifest marks this symbol as a tokenised stock.
    storage.write_manifest(
        tmp_path,
        [
            type(
                "I",
                (),
                {
                    "as_row": lambda self: {
                        "market": "SPOT",
                        "symbol": "BTCUSDT",
                        "is_reality": True,
                        "asset_class": "tokenised_stock",
                    }
                },
            )()
        ],
    )
    rows = coverage(root)
    assert rows[0]["session_gapped"] is True


# ---------------------------------------------------------------- template


def test_template_embeds_state_without_script_breakout() -> None:
    malicious = {"symbol": "</script><script>alert(1)</script>"}
    page = template.render(malicious)
    assert "</script><script>alert(1)" not in page
    # The escaped form keeps the JSON valid and inert.
    assert "<\\/script>" in page


def test_template_shows_the_notify_only_disclaimer() -> None:
    page = template.render(
        {
            "counts": {},
            "strategies": [],
            "signals": [],
            "data": [],
            "reports": [],
            "validation": None,
            "generated_at": "now",
            "status_counts": {},
        }
    )
    assert "notify-only" in page.lower()
    assert "never places orders" in page.lower()
    assert "not a guarantee" in page.lower()


def test_tester_offers_every_registered_strategy() -> None:
    """The tester dropdown is generated from the registry, not hard-coded.

    It was a literal list inside the page, which is why the LuxAlgo ports were
    runnable from the CLI but never appeared in the dashboard.
    """
    page = template.render({})
    for name in STRATEGIES:
        assert f'"{name}"' in page, name
    for name in COMBOS:
        assert f'"combo:{name}"' in page, name


def test_template_has_no_external_assets() -> None:
    """A CDN dependency would break on an air-gapped machine."""
    page = template.render(
        {
            "generated_at": "now",
            "counts": {},
            "strategies": [],
            "signals": [],
            "data": [],
            "reports": [],
            "validation": None,
        }
    )
    for marker in ("http://", "https://", "//cdn", "integrity="):
        assert marker not in page, f"external reference found: {marker}"


# ------------------------------------------------------------------ server


@pytest.fixture
def running_server(tmp_path):
    url = f"sqlite:///{tmp_path / 'reg.sqlite'}"
    _seed_registry(url)
    data_root = tmp_path / "ohlcv"
    _seed_data(data_root)
    reports = tmp_path / "reports"
    _seed_reports(reports)

    server = serve(
        state_factory=lambda: build_state(
            registry_url=url, data_root=data_root, reports_dir=reports
        ),
        reports_dir=reports,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(port: int, path: str) -> tuple[int, bytes, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read(), dict(response.getheaders())
    finally:
        conn.close()


def test_index_serves_html(running_server) -> None:
    status, body, headers = _get(running_server, "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"bitget-signal-bot" in body


def test_api_state_returns_json(running_server) -> None:
    status, body, headers = _get(running_server, "/api/state")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    payload = json.loads(body)
    assert payload["counts"]["total"] == 1
    # The page refreshes from this endpoint; it must carry the tester's
    # catalogue or the re-rendered dropdown comes back empty.
    assert payload["strategy_names"] == list(STRATEGIES)
    assert "combo:trend_pair" in payload["strategy_combos"]


def test_report_html_is_served(running_server) -> None:
    status, body, _ = _get(running_server, "/reports/SPOT_BTCUSDT_1D.html")
    assert status == 200
    assert b"report" in body


def test_csv_report_is_served(running_server) -> None:
    status, _, headers = _get(running_server, "/reports/SPOT_BTCUSDT_1D_summary.csv")
    assert status == 200
    assert headers["Content-Type"] == "text/csv"


def test_non_allowlisted_suffix_is_refused(running_server) -> None:
    """secret.env exists inside reports/ and must still be unservable."""
    status, _, _ = _get(running_server, "/reports/secret.env")
    assert status == 403


def test_path_traversal_is_blocked(running_server) -> None:
    for attempt in (
        "/reports/../secret.env",
        "/reports/..%2fsecret.env",
        "/reports/%2e%2e%2fsecret.env",
        "/reports/....//secret.env",
        "/reports//etc/passwd",
    ):
        status, body, _ = _get(running_server, attempt)
        assert status in {403, 404}, f"{attempt} returned {status}"
        assert b"TELEGRAM_BOT_TOKEN" not in body


def test_absolute_path_is_blocked(running_server) -> None:
    status, _, _ = _get(running_server, "/reports/C:%5CWindows%5Cwin.ini")
    assert status in {403, 404}


def test_unknown_route_is_404(running_server) -> None:
    status, _, _ = _get(running_server, "/nope")
    assert status == 404


def test_writes_are_rejected(running_server) -> None:
    conn = HTTPConnection("127.0.0.1", running_server, timeout=10)
    try:
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            conn.request(method, "/api/state")
            response = conn.getresponse()
            assert response.status == 405, f"{method} was not rejected"
            response.read()
    finally:
        conn.close()


def test_security_headers_present(running_server) -> None:
    _, _, headers = _get(running_server, "/")
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("X-Frame-Options") == "DENY"
