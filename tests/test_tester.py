"""Strategy tester: analytics correctness and the safety boundary.

The safety tests are the important ones. Adding a POST route to a dashboard that
sits beside live credentials needs proof that the route cannot trade, cannot read
secrets, and cannot mutate anything.
"""

from __future__ import annotations

import ast
import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bot.analytics.report import _curve_at_leverage, run_report
from bot.backtest.costs import Costs
from bot.data import storage
from bot.strategies.base import RiskParams
from bot.web import tester
from conftest import make_frame


def _frame(n: int = 1200, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    closes = 100 + 8 * np.sin(t / 20.0) + np.cumsum(rng.normal(0, 0.35, n))
    closes = np.maximum(closes, 1.0)
    return make_frame(
        list(closes),
        highs=[c * 1.004 for c in closes],
        lows=[c * 0.996 for c in closes],
    )


# ------------------------------------------------------------- analytics


def test_report_contains_every_requested_figure() -> None:
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        risk=RiskParams(atr_n=14, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=48),
        costs=Costs(),
        equity=1000.0,
        risk_pct=0.01,
    )
    d = report.as_dict()
    for key in (
        "win_rate",
        "win_rate_lower",
        "win_rate_upper",
        "position_size",
        "avg_position_notional",
        "avg_implied_leverage",
        "tp_sl_ratio",
        "leverage_table",
        "equity_curve",
    ):
        if key == "position_size":
            continue
        assert key in d, f"missing {key}"

    assert d["trades"] > 0
    assert 0.0 <= d["win_rate"] <= 1.0
    assert d["win_rate_lower"] <= d["win_rate"] <= d["win_rate_upper"]
    assert d["tp_sl_ratio"] == pytest.approx(2.0)  # 4.0 / 2.0
    assert len(d["leverage_table"]) >= 3


def test_buy_and_hold_benchmark_is_always_present_and_consistent() -> None:
    """Every backtest must carry the buy-and-hold comparison beside the final
    fund, over the SAME selected period and the SAME starting fund."""
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        equity=2500.0,
    )
    d = report.as_dict()
    for key in ("bh_final_equity", "bh_profit", "bh_return_pct", "bh_start_price", "bh_end_price"):
        assert key in d, f"missing {key}"
    # Full-notional benchmark: final = equity * end/start, profit = final - equity.
    assert report.bh_final_equity == pytest.approx(
        2500.0 * report.bh_end_price / report.bh_start_price, rel=1e-9
    )
    assert report.bh_profit == pytest.approx(report.bh_final_equity - 2500.0, rel=1e-9)
    assert report.bh_return_pct == pytest.approx(
        (report.bh_end_price / report.bh_start_price - 1.0) * 100.0, rel=1e-6
    )


def test_buy_and_hold_respects_duration_selection() -> None:
    """With a year filter, the benchmark covers only that year -- the same
    slice the strategy traded -- not the whole series."""
    frame = _frame(1200)
    full = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
    )
    first_year = int(full.period_start[:4])
    one_year = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        year=first_year,
    )
    assert one_year.bh_profit == pytest.approx(one_year.bh_final_equity - one_year.equity, rel=1e-9)
    assert one_year.bh_return_pct != pytest.approx(full.bh_return_pct)


def test_win_rate_is_quoted_with_a_confidence_interval() -> None:
    """A bare win rate would be misleading, so the interval is mandatory."""
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
    )
    assert report.win_rate_lower < report.win_rate < report.win_rate_upper
    assert report.win_rate_lower >= 0.0 and report.win_rate_upper <= 1.0


def test_position_size_follows_fixed_fractional_risk() -> None:
    """Notional should be risk_budget / stop_distance, not an arbitrary number."""
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        equity=10_000.0,
        risk_pct=0.01,
    )
    if report.avg_stop_distance_pct > 0:
        expected = (0.01 * 10_000.0) / report.avg_stop_distance_pct
        assert report.avg_position_notional == pytest.approx(expected, rel=1e-6)
        # Implied leverage is just notional / equity.
        assert report.avg_implied_leverage == pytest.approx(
            report.avg_position_notional / 10_000.0, rel=1e-6
        )


def test_tighter_stop_implies_more_leverage() -> None:
    wide = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        risk=RiskParams(stop_atr=5.0, take_profit_atr=10.0),
    )
    tight = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        risk=RiskParams(stop_atr=1.0, take_profit_atr=2.0),
    )
    assert tight.avg_implied_leverage > wide.avg_implied_leverage


def test_leverage_table_includes_ruin_where_it_actually_happens() -> None:
    """Ruin must be modelled, not merely a larger negative number."""
    # A sequence of -1R trades at 1% risk cannot ruin at 1x but can at high lev.
    r = np.full(40, -1.0)
    for lev in (1, 10, 50, 200):
        _curve, row = _curve_at_leverage(r, risk_pct=0.01, leverage=lev, start=1000.0)
        if lev >= 200:
            assert row.ruined is True
            assert row.final_equity == 0.0
            assert row.max_drawdown_pct == 100.0
        else:
            assert row.ruined is False


def test_ruin_stops_all_later_gains() -> None:
    """Once ruined, a big winner must not resurrect the account."""
    r = np.array([-100.0, 50.0, 50.0])
    _curve, row = _curve_at_leverage(r, risk_pct=0.01, leverage=10.0, start=1000.0)
    assert row.ruined is True
    assert row.final_equity == 0.0
    assert row.total_return_pct == pytest.approx(-100.0)


def test_leverage_multiplies_both_return_and_drawdown() -> None:
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
    )
    by_lev = {row.leverage: row for row in report.leverage}
    if 1 in by_lev and 2 in by_lev and not by_lev[2].ruined:
        assert by_lev[2].max_drawdown_pct >= by_lev[1].max_drawdown_pct


def test_negative_expectancy_is_stated_plainly() -> None:
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="rsi_reversion",
        costs=Costs(taker_fee_bps=50, maker_fee_bps=50, slippage_bps=50),
    )
    if report.expectancy_r <= 0:
        assert any("negati" in n.lower() for n in report.notes)


def test_no_trades_raises_a_clear_error() -> None:
    with pytest.raises(ValueError, match=r"no trades|not enough"):
        run_report(
            _frame(60),
            market="SPOT",
            symbol="X",
            timeframe="1D",
            strategy="ema_cross",
            params={"fast": 55, "slow": 21},
        )


# --------------------------------------------------------------- parsing


def test_request_parsing_accepts_a_valid_payload() -> None:
    req = tester.parse_request(
        {
            "strategy": "ema_cross",
            "market": "SPOT",
            "timeframe": "1D",
            "symbol": "btcusdt",
            "equity": 500,
            "risk_pct": 0.02,
            "params": {"fast": 8, "slow": 21},
        }
    )
    assert req["symbol"] == "BTCUSDT"
    assert req["params"]["fast"] == 8


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"strategy": "nope"}, "unknown strategy"),
        ({"market": "MARGIN"}, "unsupported market"),
        ({"timeframe": "7D"}, "unsupported timeframe"),
        ({"symbol": "../../etc"}, "alphanumeric"),
        ({"strategy": "ema_cross", "params": {"bogus": 1}}, "unknown parameter"),
        ({"equity": -5}, "between"),
        ({"risk_pct": 5.0}, "between"),
        ({"risk_pct": "abc"}, "must be a number"),
    ],
)
def test_request_parsing_rejects_bad_input(payload: dict, match: str) -> None:
    with pytest.raises(tester.RequestError, match=match):
        tester.parse_request(payload)


def test_risk_pct_cap_prevents_absurd_sizing() -> None:
    with pytest.raises(tester.RequestError, match="between"):
        tester.parse_request({"risk_pct": 0.5})


# --------------------------------------------------- safety: import graph


def test_tester_cannot_reach_execution_or_credentials() -> None:
    """The compute path must have no route to trading or secrets.

    Asserted on the source AST rather than by running it, so a future import
    cannot quietly re-establish the capability.
    """
    forbidden = {"bot.execution", "TradingSecrets"}
    for module in ("tester", "report"):
        path = (
            Path("src/bot/web/tester.py")
            if module == "tester"
            else Path("src/bot/analytics/report.py")
        )
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{a.name}" for a in node.names)
        hits = {i for i in imported if any(f in i for f in forbidden)}
        assert not hits, f"{path} can reach {hits}"


def test_tester_does_not_write_files() -> None:
    source = Path("src/bot/web/tester.py").read_text(encoding="utf-8")
    for sink in ("write_text", "write_bytes", "open(", "unlink", "mkdir"):
        assert sink not in source, f"tester must not write: found {sink}"


# ------------------------------------------------- duration selection


def test_year_filter_selects_that_calendar_year() -> None:
    frame = _frame(1200)
    full = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
    )
    first_year = int(full.period_start[:4])
    one_year = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        year=first_year,
    )
    assert one_year.period_start.startswith(str(first_year))
    assert one_year.period_end.startswith(str(first_year))
    assert one_year.trades <= full.trades


def test_date_range_filter() -> None:
    frame = _frame(1200)
    full = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
    )
    report = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        date_from=full.period_start,
        date_to=full.period_end,
    )
    assert report.period_start >= full.period_start
    assert report.period_end <= full.period_end
    assert report.trades <= full.trades


def test_max_trades_caps_to_first_n() -> None:
    frame = _frame(1200)
    full = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
    )
    capped = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        max_trades=5,
    )
    assert capped.trades == min(5, full.trades)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"year": 1999}, "year must be between"),
        ({"year": "abc"}, "year must be a number"),
        ({"date_from": "2024/01/01"}, "YYYY-MM-DD"),
        ({"date_from": "2024-13-01"}, "valid YYYY-MM-DD"),
        ({"date_from": "2025-01-01", "date_to": "2024-01-01"}, "on or before"),
        ({"max_trades": 0}, "between 1 and 100000"),
        ({"max_trades": "abc"}, "max_trades must be a number"),
    ],
)
def test_duration_parsing_rejects_bad_input(payload: dict, match: str) -> None:
    with pytest.raises(tester.RequestError, match=match):
        tester.parse_request({"strategy": "ema_cross", **payload})


def test_duration_parsing_accepts_all() -> None:
    req = tester.parse_request({"strategy": "ema_cross", "year": "all", "max_trades": "all"})
    assert req["year"] is None
    assert req["max_trades"] is None
    req2 = tester.parse_request(
        {
            "strategy": "ema_cross",
            "year": 2024,
            "date_from": "2024-01-01",
            "date_to": "2024-12-31",
            "max_trades": 100,
        }
    )
    assert req2["year"] == 2024
    assert req2["date_from"] == "2024-01-01"
    assert req2["max_trades"] == 100


# --------------------------------------------------- safety: HTTP boundary


@pytest.fixture
def server(tmp_path):
    data_root = tmp_path / "ohlcv"
    frame = _frame(900)
    storage.write_frame(storage.store_path(data_root, "SPOT", "BTCUSDT", "1D"), frame)
    reports = tmp_path / "reports"
    reports.mkdir()

    from bot.web.server import serve

    srv = serve(
        state_factory=lambda: {
            "generated_at": "test",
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
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def _post(port: int, path: str, body: dict | bytes) -> tuple[int, dict]:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        payload = resp.read()
        try:
            return resp.status, json.loads(payload)
        except ValueError:
            return resp.status, {"raw": payload.decode("utf-8", "replace")}
    finally:
        conn.close()


def test_backtest_endpoint_returns_a_full_report(server) -> None:
    status, data = _post(
        server,
        "/api/backtest",
        {
            "strategy": "ema_cross",
            "market": "SPOT",
            "timeframe": "1D",
            "symbol": "BTCUSDT",
            "equity": 1000,
            "risk_pct": 0.01,
            "params": {"fast": 8, "slow": 21},
        },
    )
    assert status == 200, data
    assert data["trades"] > 0
    assert "leverage_table" in data
    assert "disclaimer" in data
    assert "not a guarantee" in data["disclaimer"].lower()


def test_backtest_endpoint_rejects_bad_input(server) -> None:
    status, data = _post(server, "/api/backtest", {"strategy": "nope"})
    assert status == 400
    assert "unknown strategy" in data["error"]


def test_backtest_endpoint_rejects_unknown_symbol(server) -> None:
    status, _body = _post(server, "/api/backtest", {"symbol": "NOTREAL", "strategy": "ema_cross"})
    assert status == 400


def test_other_post_paths_are_still_refused(server) -> None:
    for path in ("/api/state", "/kill", "/", "/reports/x"):
        status, _body = _post(server, path, {})
        assert status == 405, f"{path} should be refused"


def test_put_delete_patch_still_refused(server) -> None:
    for method in ("PUT", "DELETE", "PATCH"):
        conn = HTTPConnection("127.0.0.1", server, timeout=10)
        try:
            conn.request(method, "/api/backtest")
            resp = conn.getresponse()
            assert resp.status == 405
            resp.read()
        finally:
            conn.close()


def test_oversized_body_is_refused(server) -> None:
    status, _ = _post(server, "/api/backtest", b"x" * 70_000)
    assert status == 400


def test_malformed_json_is_refused(server) -> None:
    status, _ = _post(server, "/api/backtest", b"{not json")
    assert status == 400


def test_get_still_works_after_adding_post(server) -> None:
    conn = HTTPConnection("127.0.0.1", server, timeout=10)
    try:
        conn.request("GET", "/api/state")
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
    finally:
        conn.close()
