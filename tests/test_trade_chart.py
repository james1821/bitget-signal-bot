"""Trade-chart viewer: engine diagnostics, records, chart payloads, API safety.

The viewer must show the exact trade rows the metrics were computed from, the
exact candles the engine saw, and the stop/target levels that were actually
recorded. These tests pin those guarantees and the diagnostic-only nature of
the new engine columns.
"""

from __future__ import annotations

import json
import re
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bot.analytics.report import run_report
from bot.analytics.trade_chart import (
    _stop_path,
    _target_path,
    build_chart_payload,
    build_trade_records,
    parse_levels,
    trade_record,
)
from bot.backtest.costs import Costs
from bot.backtest.engine import TRADE_COLUMNS, run_backtest
from bot.data import storage
from bot.strategies.base import LONG, RiskParams, Signals
from bot.web import template, tester
from bot.web.server import ROUTES, serve
from bot.web.state import build_state, trade_history
from conftest import DAY_MS, atr_bars, flat_signals, make_frame

ZERO_COST = Costs(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, funding_enabled=False)


def _hold(n: int, side: int) -> Signals:
    return flat_signals(n, dict.fromkeys(range(n), side))


def _run(frame, signals, *, risk, costs=ZERO_COST, perp=False):
    return run_backtest(frame, signals, risk=risk, costs=costs, interval_ms=DAY_MS, perp=perp)


def _rising_then_falling(steps: int = 8) -> list[float]:
    rise = [100.0 + 0.5 * i for i in range(steps + 1)]
    fall = [100.0 + 0.5 * steps - 0.5 * i for i in range(1, steps + 1)]
    return rise + fall


def _frame(n: int = 800, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    closes = 100 + 8 * np.sin(t / 20.0) + np.cumsum(rng.normal(0, 0.35, n))
    closes = np.maximum(closes, 1.0)
    return make_frame(
        list(closes),
        highs=[c * 1.004 for c in closes],
        lows=[c * 0.996 for c in closes],
    )


def _row(**overrides) -> dict:
    base = {
        "entry_ts": 1000.0,
        "exit_ts": 2000.0,
        "side": 1.0,
        "entry_price": 100.0,
        "exit_price": 104.0,
        "stop_price": 98.0,
        "target_price": 104.0,
        "risk_per_unit": 2.0,
        "bars_held": 2.0,
        "exit_reason": "target",
        "gross_r": 2.0,
        "r_multiple": 1.8,
        "return_pct": 3.6,
        "fees_paid": 0.1,
        "funding_paid": 0.0,
        "fees_r": 0.05,
        "funding_r": 0.0,
        "slippage_r": 0.03,
        "exit_gap": False,
        "both_levels_touched": False,
        "stop_path": '[[1000, 98.0, "initial"]]',
        "target_path": "[[1000, 104.0]]",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------- engine diagnostics


def test_trailing_stop_path_records_exact_moves_without_changing_execution() -> None:
    frame = atr_bars(_rising_then_falling(8))
    risk = RiskParams(
        atr_n=1, stop_atr=2.0, take_profit_atr=100.0, max_holding_bars=100, trail_atr=2.0
    )
    result = _run(frame, _hold(len(frame), LONG), risk=risk)
    trade = result.trades.iloc[0]
    # Execution result is unchanged from the pre-diagnostics engine tests.
    assert trade["exit_reason"] == "trail"
    assert trade["exit_price"] == pytest.approx(102.5)
    assert trade["gross_r"] == pytest.approx(1.0)
    # Initial levels stay the original ones; the trail is a separate path.
    assert trade["stop_price"] == pytest.approx(98.5)
    assert trade["target_price"] == pytest.approx(200.5)

    stop_path = json.loads(trade["stop_path"])
    target_path = json.loads(trade["target_path"])
    assert len(stop_path) >= 2
    assert stop_path[0][0] == int(trade["entry_ts"])
    assert stop_path[0][1] == pytest.approx(98.5)
    assert stop_path[0][2] == "initial"
    assert stop_path[-1][1] == pytest.approx(102.5)
    assert stop_path[-1][2] == "trail"
    assert [p[0] for p in stop_path] == sorted(p[0] for p in stop_path)
    assert [p[1] for p in stop_path] == sorted(p[1] for p in stop_path)
    assert len(target_path) == 1
    assert target_path[0][0] == int(trade["entry_ts"])
    assert target_path[0][1] == pytest.approx(200.5)
    assert not bool(trade["both_levels_touched"])
    assert not bool(trade["exit_gap"])


def test_gap_through_stop_is_flagged_and_fills_at_open() -> None:
    prices = [100.0, 100.0, 95.0]
    frame = atr_bars(
        prices,
        opens=[100.0, 100.0, 95.0],
        highs=[100.5, 100.5, 96.0],
        lows=[99.5, 99.5, 94.0],
    )
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    result = _run(frame, _hold(3, LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(95.0)
    assert bool(trade["exit_gap"]) is True
    assert bool(trade["both_levels_touched"]) is False
    assert json.loads(trade["stop_path"])[-1][1] == pytest.approx(98.0)


def test_both_levels_touched_marks_stop_first() -> None:
    frame = atr_bars(
        [100.0, 100.0, 101.0],
        opens=[100.0, 100.0, 100.0],
        highs=[100.5, 100.5, 105.0],
        lows=[99.5, 99.5, 97.0],
    )
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=100)
    result = _run(frame, _hold(3, LONG), risk=risk)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(98.0)
    assert bool(trade["both_levels_touched"]) is True
    assert bool(trade["exit_gap"]) is False


def test_cost_components_in_r_reconcile_with_net_r() -> None:
    frame = atr_bars([100.0] * 10, funding_rate=0.001)
    risk = RiskParams(atr_n=1, stop_atr=2.0, take_profit_atr=4.0, max_holding_bars=3)
    costs = Costs(taker_fee_bps=6.0, maker_fee_bps=6.0, slippage_bps=5.0, funding_enabled=True)
    result = _run(frame, _hold(10, LONG), risk=risk, costs=costs, perp=True)
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "timeout"
    assert trade["fees_r"] > 0
    assert trade["slippage_r"] > 0
    assert trade["funding_r"] > 0
    assert trade["r_multiple"] == pytest.approx(
        trade["gross_r"] - trade["fees_r"] - trade["funding_r"], abs=1e-9
    )
    assert trade["fees_paid"] > 0
    assert trade["funding_paid"] > 0


def test_empty_trade_frame_keeps_diagnostic_columns() -> None:
    frame = atr_bars([100.0] * 5)
    result = _run(frame, flat_signals(5), risk=RiskParams())
    assert result.trades.empty
    for column in ("stop_path", "target_path", "exit_gap", "both_levels_touched", "fees_r"):
        assert column in TRADE_COLUMNS
        assert column in result.trades.columns


# --------------------------------------------------------- trade records


def test_parse_levels_handles_legacy_and_malformed_records() -> None:
    assert parse_levels(None) == []
    assert parse_levels(float("nan")) == []
    assert parse_levels("") == []
    assert parse_levels("nan") == []
    assert parse_levels("not json") == []
    assert parse_levels('{"a": 1}') == []
    assert parse_levels('[[1, 2.5, "initial"], [2, 3.0]]') == [
        [1, 2.5, "initial"],
        [2, 3.0],
    ]
    raw = '[[10, 5.0, "initial"], [10, 6.0, "trail"], [20, 7.0, "trail"]]'
    assert _stop_path(raw) == [
        {"ts": 10, "price": 6.0, "reason": "trail"},
        {"ts": 20, "price": 7.0, "reason": "trail"},
    ]
    assert _target_path("[[10, 20.0], [10, 21.0]]") == [{"ts": 10, "price": 21.0}]


def test_trade_record_preserves_recorded_levels_and_real_sizing() -> None:
    rec = trade_record(
        _row(),
        0,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8},
        equity_before=1000.0,
        risk_pct=0.01,
    )
    assert rec["initial_stop"] == 98.0
    assert rec["initial_target"] == 104.0
    assert rec["final_stop"] == 98.0
    assert rec["risk_amount"] == pytest.approx(10.0)
    assert rec["position_size"] == pytest.approx(5.0)
    assert rec["position_notional"] == pytest.approx(500.0)
    assert rec["realized_pnl"] == pytest.approx(18.0)
    assert rec["normalized_sizing"] is False
    assert rec["fees_r"] == pytest.approx(0.05)
    assert rec["fees_amount"] == pytest.approx(0.5)
    assert rec["has_stop_path"] is True
    assert rec["trailing_used"] is False
    assert rec["direction"] == "LONG"
    assert rec["params_text"] == "fast=8"


def test_trade_record_normalizes_sizing_and_tolerates_legacy_columns() -> None:
    row = {
        "entry_ts": 1000.0,
        "exit_ts": 2000.0,
        "side": -1.0,
        "entry_price": 100.0,
        "exit_price": 96.0,
        "stop_price": 102.0,
        "target_price": 92.0,
        "risk_per_unit": 2.0,
        "bars_held": 1.0,
        "exit_reason": "target",
        "gross_r": 2.0,
        "r_multiple": 1.5,
        "return_pct": 3.0,
    }
    rec = trade_record(
        row,
        3,
        market="SPOT",
        symbol="XRPUSDT",
        timeframe="4H",
        strategy="s",
        params="fast=8",
    )
    assert rec["direction"] == "SHORT"
    assert rec["normalized_sizing"] is True
    assert rec["risk_amount"] == 1.0
    assert rec["position_size"] == pytest.approx(0.5)
    assert rec["realized_pnl"] == pytest.approx(1.5)
    assert rec["fees_r"] is None and rec["fees_amount"] is None
    assert rec["has_stop_path"] is False
    assert rec["stop_changes"] == 0
    assert rec["final_stop"] == 102.0
    assert rec["params_text"] == "fast=8"
    assert rec["holding_hours"] == pytest.approx(4.0)


def test_build_trade_records_compounds_equity_like_the_tester() -> None:
    trades = pd.DataFrame(
        [
            _row(r_multiple=1.0),
            _row(entry_ts=3000.0, exit_ts=4000.0, r_multiple=-0.5),
        ]
    )
    records = build_trade_records(
        trades,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        equity=1000.0,
        risk_pct=0.01,
    )
    assert records[0]["equity_before"] == pytest.approx(1000.0)
    assert records[0]["risk_amount"] == pytest.approx(10.0)
    assert records[1]["equity_before"] == pytest.approx(1010.0)
    assert records[1]["risk_amount"] == pytest.approx(10.1)
    assert records[1]["index"] == 1


# ---------------------------------------------------------- chart payload


def test_chart_payload_uses_exact_frame_candles_and_trade_indices() -> None:
    frame = _frame()
    report = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        equity=1000.0,
        risk_pct=0.01,
    )
    assert report.trade_records
    assert len(report.trade_records) == len(report.chart_trades)
    row = report.chart_trades.iloc[0]
    rec = report.trade_records[0]
    assert rec["entry_price"] == pytest.approx(row["entry_price"])
    assert rec["initial_stop"] == pytest.approx(row["stop_price"])
    assert rec["initial_target"] == pytest.approx(row["target_price"])
    assert rec["r_multiple"] == pytest.approx(row["r_multiple"])

    payload = build_chart_payload(rec, row, report.chart_frame, context_bars=5)
    candles = payload["candles"]
    assert payload["candles"][payload["entry_index"]]["ts"] == int(row["entry_ts"])
    assert candles[payload["exit_index"]]["ts"] == int(row["exit_ts"])
    assert payload["signal_index"] == payload["entry_index"] - 1
    assert payload["trade"]["initial_stop"] == pytest.approx(rec["initial_stop"])
    assert isinstance(payload["trade"]["stop_path"], list)
    assert payload["trade"]["stop_path"][0]["price"] == pytest.approx(row["stop_price"])

    by_ts = report.chart_frame.set_index("ts")
    for candle in candles:
        source = by_ts.loc[candle["ts"]]
        assert candle["open"] == pytest.approx(float(source["open"]))
        assert candle["high"] == pytest.approx(float(source["high"]))
        assert candle["low"] == pytest.approx(float(source["low"]))
        assert candle["close"] == pytest.approx(float(source["close"]))
    assert payload["context_bars"] == 5


def test_chart_payload_rejects_missing_frame() -> None:
    rec = trade_record(
        _row(), 0, market="SPOT", symbol="BTCUSDT", timeframe="1D", strategy="s"
    )
    with pytest.raises(ValueError, match="no price frame"):
        build_chart_payload(rec, _row(), make_frame([]))


# ------------------------------------------------------ tester API + state


@pytest.fixture
def tester_env(tmp_path):
    data_root = tmp_path / "ohlcv"
    storage.write_frame(storage.store_path(data_root, "SPOT", "BTCUSDT", "1D"), _frame())
    reports = tmp_path / "reports"
    reports.mkdir()
    return data_root, reports


def _backtest_payload() -> dict:
    return {
        "strategy": "ema_cross",
        "market": "SPOT",
        "timeframe": "1D",
        "symbol": "BTCUSDT",
        "equity": 1000,
        "risk_pct": 0.01,
        "params": {"fast": 8, "slow": 21},
    }


def test_tester_run_cache_serves_exact_trade_chart(tester_env) -> None:
    data_root, reports = tester_env
    out = tester.handle(_backtest_payload(), data_root=data_root)
    run_id = out["run_id"]
    payload = tester.trade_chart(
        {"source": "run", "run_id": run_id, "trade_index": 0},
        data_root=data_root,
        reports_dir=reports,
    )
    assert payload["source"] == "run"
    assert payload["run_id"] == run_id
    rec = out["trade_records"][0]
    assert payload["trade"]["entry_price"] == pytest.approx(rec["entry_price"])
    assert payload["trade"]["initial_stop"] == pytest.approx(rec["initial_stop"])
    assert payload["trade"]["normalized_sizing"] is False
    assert payload["candles"][payload["entry_index"]]["ts"] == rec["entry_ts"]
    assert payload["trade"]["stop_path"][0]["price"] == pytest.approx(rec["initial_stop"])


def test_report_source_chart_and_normalized_sizing(tester_env) -> None:
    data_root, reports = tester_env
    report = run_report(
        _frame(),
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        equity=1000.0,
        risk_pct=0.01,
    )
    csv = report.chart_trades.copy()
    csv["strategy"] = "ema_cross"
    csv["params"] = '{"fast": 8, "slow": 21}'
    csv.to_csv(reports / "SPOT_BTCUSDT_1D_trades.csv", index=False)

    payload = tester.trade_chart(
        {"source": "report", "report": "SPOT_BTCUSDT_1D", "trade_index": 0, "context_bars": 3},
        data_root=data_root,
        reports_dir=reports,
    )
    assert payload["source"] == "report"
    assert payload["report"] == "SPOT_BTCUSDT_1D"
    assert payload["trade"]["normalized_sizing"] is True
    assert payload["trade"]["risk_amount"] == 1.0
    assert payload["trade"]["strategy"] == "ema_cross"
    assert payload["trade"]["initial_stop"] == pytest.approx(
        float(report.chart_trades.iloc[0]["stop_price"])
    )
    assert payload["trade"]["has_stop_path"] is True
    assert payload["trade"]["stop_path"]


# ------------------------------------------------- continuous trade timeline


def _write_timeline_report(reports: Path, frame: pd.DataFrame) -> None:
    report = run_report(
        frame,
        market="SPOT",
        symbol="BTCUSDT",
        timeframe="1D",
        strategy="ema_cross",
        params={"fast": 8, "slow": 21},
        equity=1000.0,
        risk_pct=0.01,
    )
    csv = report.chart_trades.copy()
    csv["strategy"] = "ema_cross"
    csv["params"] = '{"fast": 8, "slow": 21}'
    csv.to_csv(reports / "SPOT_BTCUSDT_1D_trades.csv", index=False)


def test_timeline_covers_every_trade_on_one_candle_series(tester_env) -> None:
    data_root, reports = tester_env
    frame = _frame()
    _write_timeline_report(reports, frame)

    out = tester.trade_timeline(
        {"report": "SPOT_BTCUSDT_1D"},
        data_root=data_root,
        reports_dir=reports,
    )
    assert out["source"] == "report"
    assert out["symbol"] == "BTCUSDT"
    assert out["trade_count"] > 1
    assert out["trade_count"] == len(out["trades"])
    assert out["wins"] + out["losses"] == out["trade_count"]

    candles = out["candles"]
    assert len(candles) == out["bar_count"]
    # One continuous series: strictly increasing timestamps, no gaps introduced
    # by aggregating across trades.
    stamps = [c["ts"] for c in candles]
    assert stamps == sorted(stamps)
    assert len(set(stamps)) == len(stamps)

    last = len(candles) - 1
    for trade in out["trades"]:
        assert 0 <= trade["entry_index"] <= last
        assert trade["entry_index"] <= trade["exit_index"] <= last
    # Entries are ordered by time, so the chart reads left to right.
    entries = [t["entry_index"] for t in out["trades"]]
    assert entries == sorted(entries)
    # The first trade starts at the first bar and the last exit is at the end.
    assert out["trades"][0]["entry_index"] == 0
    assert out["trades"][-1]["exit_index"] == last


def test_timeline_downsampling_keeps_true_highs_and_lows(tester_env) -> None:
    data_root, reports = tester_env
    frame = _frame(n=800)
    _write_timeline_report(reports, frame)

    full = tester.trade_timeline(
        {"report": "SPOT_BTCUSDT_1D", "target_bars": 3000},
        data_root=data_root,
        reports_dir=reports,
    )
    coarse = tester.trade_timeline(
        {"report": "SPOT_BTCUSDT_1D", "target_bars": 60},
        data_root=data_root,
        reports_dir=reports,
    )
    assert coarse["downsampled"] is True
    # Bucket size is rounded up, so the series lands at or just under the target.
    assert 55 <= coarse["bar_count"] <= 60
    assert coarse["bar_count"] < full["bar_count"]
    # Aggregation must not invent or drop extremes: the overall envelope of the
    # coarse series equals the envelope of the exact series.
    assert max(c["high"] for c in coarse["candles"]) == pytest.approx(
        max(c["high"] for c in full["candles"])
    )
    assert min(c["low"] for c in coarse["candles"]) == pytest.approx(
        min(c["low"] for c in full["candles"])
    )
    # The same trades remain marked, still in range.
    assert coarse["trade_count"] == full["trade_count"]
    last = coarse["bar_count"] - 1
    for trade in coarse["trades"]:
        assert 0 <= trade["entry_index"] <= last
        assert trade["entry_index"] <= trade["exit_index"] <= last


def test_timeline_rejects_bad_requests(tester_env) -> None:
    data_root, reports = tester_env
    _write_timeline_report(reports, _frame())
    for payload, match in (
        ({"report": "../secret"}, "simple report stem"),
        ({"report": "nope"}, "trade report not found"),
        ({"report": "SPOT_BTCUSDT_1D", "target_bars": 5}, "between"),
        ({"report": "SPOT_BTCUSDT_1D", "strategy": "not_a_strategy"}, "no trades for strategy"),
    ):
        with pytest.raises(tester.RequestError, match=match):
            tester.trade_timeline(payload, data_root=data_root, reports_dir=reports)


def test_timeline_route_is_post_only_and_served(tester_env) -> None:
    data_root, reports = tester_env
    _write_timeline_report(reports, _frame())
    assert "/api/trade-timeline" in ROUTES

    srv = serve(
        state_factory=lambda: {"generated_at": "test", "counts": {}, "trade_history": []},
        reports_dir=reports,
        data_root=data_root,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        conn = HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request(
                "POST",
                "/api/trade-timeline",
                body=json.dumps({"report": "SPOT_BTCUSDT_1D"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            body = json.loads(resp.read())
            assert resp.status == 200, body
            assert body["candles"]
            assert body["trades"]
            assert body["symbol"] == "BTCUSDT"
        finally:
            conn.close()

        conn = HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request(
                "POST",
                "/api/trade-timeline",
                body=json.dumps({"report": "../escape"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 400
            assert "simple report stem" in json.loads(resp.read())["error"]
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"source": "run", "run_id": "missing", "trade_index": 0}, "expired"),
        ({"source": "bogus", "trade_index": 0}, "unknown trade chart source"),
        ({"source": "report", "report": "../secret", "trade_index": 0}, "simple report stem"),
        ({"source": "report", "report": "nope", "trade_index": 0}, "trade report not found"),
        ({"source": "report", "report": "SPOT_BTCUSDT_1D", "trade_index": -1}, "between"),
        ({"source": "run", "run_id": "x", "trade_index": 0, "context_bars": 500}, "between"),
    ],
)
def test_trade_chart_rejects_bad_requests(tester_env, payload: dict, match: str) -> None:
    data_root, reports = tester_env
    with pytest.raises(tester.RequestError, match=match):
        tester.trade_chart(payload, data_root=data_root, reports_dir=reports)


def test_trade_chart_rejects_out_of_range_index(tester_env) -> None:
    data_root, reports = tester_env
    out = tester.handle(_backtest_payload(), data_root=data_root)
    with pytest.raises(tester.RequestError, match="out of range"):
        tester.trade_chart(
            {"source": "run", "run_id": out["run_id"], "trade_index": out["trades"]},
            data_root=data_root,
            reports_dir=reports,
        )


def test_trade_chart_http_route_serves_payload_and_rejects_bad_run(tester_env) -> None:
    data_root, reports = tester_env
    assert "/api/trade-chart" in ROUTES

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
            "trade_history": [],
        },
        reports_dir=reports,
        data_root=data_root,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]

        def post(path: str, body: dict) -> tuple[int, dict]:
            conn = HTTPConnection("127.0.0.1", port, timeout=30)
            try:
                conn.request(
                    "POST",
                    path,
                    body=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, json.loads(raw)
            finally:
                conn.close()

        status, run = post("/api/backtest", _backtest_payload())
        assert status == 200, run
        status, chart = post(
            "/api/trade-chart",
            {"source": "run", "run_id": run["run_id"], "trade_index": 0},
        )
        assert status == 200, chart
        assert chart["candles"]
        assert chart["trade"]["symbol"] == "BTCUSDT"

        status, err = post(
            "/api/trade-chart", {"source": "run", "run_id": "gone", "trade_index": 0}
        )
        assert status == 400
        assert "expired" in err["error"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_state_trade_history_reads_persisted_report_trades(tmp_path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    row = _row()
    row.update({"strategy": "ema_cross", "params": '{"fast": 8}', "fold": 2, "regime": "bull"})
    pd.DataFrame([row]).to_csv(reports / "SPOT_BTCUSDT_1D_trades.csv", index=False)

    hist = trade_history(reports)
    assert len(hist) == 1
    rec = hist[0]
    assert rec["source"] == "report"
    assert rec["report"] == "SPOT_BTCUSDT_1D"
    assert rec["index"] == 0
    assert rec["market"] == "SPOT"
    assert rec["symbol"] == "BTCUSDT"
    assert rec["timeframe"] == "1D"
    assert rec["strategy"] == "ema_cross"
    assert rec["initial_stop"] == 98.0
    assert rec["fold"] == 2
    assert rec["regime"] == "bull"

    url = f"sqlite:///{tmp_path / 'reg.sqlite'}"
    state = build_state(registry_url=url, data_root=tmp_path / "ohlcv", reports_dir=reports)
    assert len(state["trade_history"]) == 1


# ------------------------------------------------------------ dashboard UI


def test_template_exposes_trade_viewer_controls_and_functions() -> None:
    source = Path("src/bot/web/template.py").read_text(encoding="utf-8")
    page = template.render(
        {
            "generated_at": "now",
            "counts": {},
            "strategies": [],
            "signals": [],
            "data": [],
            "reports": [],
            "validation": None,
            "trade_history": [],
        }
    )
    for marker in (
        "trade-modal",
        "tm-prev",
        "tm-next",
        "tm-close",
        "trade-history",
        "tb-strategy",
        "tb-symbol",
        "tb-timeframe",
        "tb-side",
        "tb-outcome",
        "tb-exit",
        "tb-sort",
        "trade-timeline",
        "tl-report",
        "tl-chart",
        "tl-bars",
        "tl-status",
        "tl-download",
    ):
        assert marker in page, marker
    match = re.search(r"<script>\n(.*?)</script>", source, re.S)
    assert match, "dashboard script block not found"
    js = match.group(1)
    for function in (
        "renderTradeBrowser",
        "filterTrades",
        "openTrade",
        "showTrade",
        "closeTrade",
        "tradeSvg",
        "wireTradeChartHover",
        "renderTradeModal",
        "tradeDetailsHtml",
        "wireModalControls",
        "fmtPrice",
        "timelineSvg",
        "renderTimeline",
        "loadTimeline",
        "downloadTimelineCsv",
        "setTimelineStatus",
    ):
        assert f"function {function}(" in js, function
    assert "renderTradeBrowser();" in js
    assert "wireModalControls();" in js
    assert "/api/trade-chart" in js
    assert "/api/trade-timeline" in js
    # The download button must go through the existing read-only report route,
    # not invent a new path for serving files.
    assert 'report + "_trades.csv"' in js
    assert "trade_index" in js
