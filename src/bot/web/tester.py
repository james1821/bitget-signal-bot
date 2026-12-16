"""The single compute endpoint the Test button uses.

Security posture, stated precisely because this file changes the dashboard's
defaults from "GET only" to "GET, plus one POST that computes":

- It cannot place, amend or cancel an order. There is no import path from here to
  ``bot.execution``: that module is not imported anywhere in this package, and a
  test asserts it stays that way.
- It never reads credentials. ``TradingSecrets`` is not imported here either.
- It cannot mutate the registry, the signal log, the kill switch or any file. The
  handler writes nothing; the only effects are a return value.
- Inputs are validated into an allow-list: strategy must be a known name, params
  must be known numeric keys, numeric fields are bound-checked. Nothing is passed
  through to a shell, a path, or an API call.
- Data comes from local Parquet that was already downloaded with public endpoints,
  so the tester works with no account and no connection.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from bot.analytics.report import BacktestReport, run_report
from bot.analytics.trade_chart import (
    build_chart_payload,
    build_timeline_payload,
    trade_record,
)
from bot.backtest.costs import Costs
from bot.backtest.data import DataNotFoundError, available_series, load_frame
from bot.data.catalog import ASSET_CLASS_LABELS, get_catalog
from bot.strategies import COMBOS, STRATEGIES, get_strategy, resolve_strategy_name
from bot.strategies.base import RiskParams

logger = logging.getLogger(__name__)

MAX_EQUITY = 10_000_000.0
MIN_EQUITY = 10.0
MAX_RISK_PCT = 0.20


class RequestError(ValueError):
    """Invalid tester input. Reported to the browser as a 400."""


@dataclass(slots=True)
class CachedRun:
    """The exact backtest result behind a run_id, for chart inspection."""

    report: BacktestReport
    frame: pd.DataFrame
    trades: pd.DataFrame


_RUN_CACHE: OrderedDict[str, CachedRun] = OrderedDict()
_RUN_CACHE_LOCK = threading.Lock()
_MAX_CACHED_RUNS = 8
_REPORT_STEM = re.compile(r"^[A-Za-z0-9._-]+$")


def _num(payload: dict[str, Any], key: str, default: float, *, lo: float, hi: float) -> float:
    raw = payload.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise RequestError(f"{key} must be a number") from None
    if not lo <= value <= hi:
        raise RequestError(f"{key} must be between {lo} and {hi}")
    return value


def parse_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate an untrusted tester request into known-safe values."""
    if not isinstance(payload, dict):
        raise RequestError("request body must be a JSON object")

    strategy = str(payload.get("strategy", "ema_cross"))
    if not strategy.startswith("combo:"):
        strategy = resolve_strategy_name(strategy)
    if strategy not in STRATEGIES and not strategy.startswith("combo:"):
        raise RequestError(f"unknown strategy {strategy!r}")
    if strategy.startswith("combo:") and strategy.removeprefix("combo:") not in COMBOS:
        raise RequestError(f"unknown combination {strategy!r}")

    market = str(payload.get("market", "SPOT"))
    if market not in {"SPOT", "USDT-FUTURES"}:
        raise RequestError(f"unsupported market {market!r}")

    timeframe = str(payload.get("timeframe", "1D"))
    if timeframe not in {"15m", "1H", "4H", "1D"}:
        raise RequestError(f"unsupported timeframe {timeframe!r}")

    symbol = str(payload.get("symbol", "BTCUSDT")).upper()
    if not symbol.isalnum() or len(symbol) > 24:
        raise RequestError("symbol must be alphanumeric and short")

    # Parameters are restricted to the strategy's own declared grid keys.
    # A combination's membership is fixed by its preset, so no params are allowed.
    declared = (
        set()
        if strategy.startswith("combo:")
        else {spec.name for spec in get_strategy(strategy).param_specs()}
    )
    raw_params = payload.get("params") or {}
    if not isinstance(raw_params, dict):
        raise RequestError("params must be an object")
    params: dict[str, float | int] = {}
    for key, raw in raw_params.items():
        if key not in declared:
            raise RequestError(f"unknown parameter {key!r} for {strategy}")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise RequestError(f"parameter {key} must be numeric") from None
        params[key] = int(value) if value.is_integer() else value

    # Duration selection (optional): year, explicit from/to dates, first-N
    # trades. All validated here so run_report only ever sees sane values.
    year = None
    if payload.get("year") not in (None, "", "all"):
        try:
            year = int(payload["year"])
        except (TypeError, ValueError):
            raise RequestError("year must be a number") from None
        if not 2013 <= year <= 2100:
            raise RequestError("year must be between 2013 and 2100")

    def _date(key: str) -> str | None:
        raw = payload.get(key)
        if raw in (None, ""):
            return None
        text = str(raw)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            raise RequestError(f"{key} must be YYYY-MM-DD")
        try:
            parsed = date.fromisoformat(text)
        except ValueError:
            raise RequestError(f"{key} must be a valid YYYY-MM-DD date") from None
        if not 2013 <= parsed.year <= 2100:
            raise RequestError(f"{key} year must be between 2013 and 2100")
        return text

    date_from = _date("date_from")
    date_to = _date("date_to")
    if date_from and date_to and date_from > date_to:
        raise RequestError("date_from must be on or before date_to")

    max_trades = None
    if payload.get("max_trades") not in (None, "", "all"):
        try:
            max_trades = int(payload["max_trades"])
        except (TypeError, ValueError):
            raise RequestError("max_trades must be a number") from None
        if not 1 <= max_trades <= 100_000:
            raise RequestError("max_trades must be between 1 and 100000")

    # Strategy-specific research defaults (e.g. 15 Min Trade risks 2% and has
    # no fixed take-profit). These are defaults only; the request may override.
    strategy_cls = None if strategy.startswith("combo:") else get_strategy(strategy)
    default_risk_pct = (
        float(strategy_cls.default_risk_pct)
        if strategy_cls is not None and strategy_cls.default_risk_pct is not None
        else 0.01
    )
    strategy_risk = strategy_cls.default_risk() if strategy_cls is not None else None
    default_stop = strategy_risk.stop_atr if strategy_risk is not None else 2.0
    default_tp = strategy_risk.take_profit_atr if strategy_risk is not None else 4.0
    default_hold = strategy_risk.max_holding_bars if strategy_risk is not None else 48
    default_atr = strategy_risk.atr_n if strategy_risk is not None else 14
    default_daily_loss = strategy_risk.max_daily_loss_r if strategy_risk is not None else 0.0

    return {
        "strategy": strategy,
        "market": market,
        "timeframe": timeframe,
        "symbol": symbol,
        "params": params,
        "equity": _num(payload, "equity", 1000.0, lo=MIN_EQUITY, hi=MAX_EQUITY),
        "risk_pct": _num(payload, "risk_pct", default_risk_pct, lo=0.0001, hi=MAX_RISK_PCT),
        "stop_atr": _num(payload, "stop_atr", default_stop, lo=0.1, hi=50.0),
        "take_profit_atr": _num(payload, "take_profit_atr", default_tp, lo=0.0, hi=100.0),
        "max_holding_bars": int(
            _num(payload, "max_holding_bars", default_hold, lo=1, hi=5000)
        ),
        "atr_n": int(_num(payload, "atr_n", default_atr, lo=2, hi=200)),
        "max_daily_loss_r": _num(
            payload, "max_daily_loss_r", default_daily_loss, lo=0.0, hi=100.0
        ),
        "fee_bps": _num(payload, "fee_bps", 6.0, lo=0.0, hi=200.0),
        "slippage_bps": _num(payload, "slippage_bps", 5.0, lo=0.0, hi=200.0),
        "year": year,
        "date_from": date_from,
        "date_to": date_to,
        "max_trades": max_trades,
    }


def handle(payload: dict[str, Any], *, data_root: Path) -> dict[str, Any]:
    """Run one backtest and return the report dict."""
    req = parse_request(payload)

    try:
        frame = load_frame(data_root, req["market"], req["symbol"], req["timeframe"])
    except DataNotFoundError as exc:
        raise RequestError(str(exc)) from None

    strategy_cls = None if req["strategy"].startswith("combo:") else get_strategy(req["strategy"])
    risk_overrides = dict(
        atr_n=req["atr_n"],
        stop_atr=req["stop_atr"],
        take_profit_atr=req["take_profit_atr"],
        max_holding_bars=req["max_holding_bars"],
        max_daily_loss_r=req["max_daily_loss_r"],
    )
    base_risk = strategy_cls.default_risk() if strategy_cls is not None else None
    if base_risk is not None and hasattr(strategy_cls, "risk_for_params"):
        base_risk = strategy_cls.risk_for_params(req["params"])
    # Preserve strategy-specific execution rules (e.g. sr_perp's limit entries,
    # cost gate, wide stop floor and disabled signal exits) while letting the
    # tester form override the fields it exposes.
    risk = (
        replace(base_risk, **risk_overrides)
        if base_risk is not None
        else RiskParams(**risk_overrides)
    )
    # Funding is charged only on perpetual data, matching the rest of the project.
    # sr_perp's limit entries pay the Bitget maker fee (2 bps) while exits pay
    # the taker fee from the form; other strategies keep the historical model.
    if req["strategy"] == "Claudes_SupandRes":
        costs = strategy_cls.costs_from_params(
            req["params"], funding_enabled=req["market"] != "SPOT"
        )
    else:
        maker_bps = 2.0 if req["strategy"] == "sr_perp" else req["fee_bps"]
        costs = Costs(
            taker_fee_bps=req["fee_bps"],
            maker_fee_bps=maker_bps,
            slippage_bps=req["slippage_bps"],
            funding_enabled=req["market"] != "SPOT",
        )

    try:
        report = run_report(
            frame,
            market=req["market"],
            symbol=req["symbol"],
            timeframe=req["timeframe"],
            strategy=req["strategy"],
            params=req["params"],
            risk=risk,
            costs=costs,
            equity=req["equity"],
            risk_pct=req["risk_pct"],
            year=req["year"],
            date_from=req["date_from"],
            date_to=req["date_to"],
            max_trades=req["max_trades"],
        )
    except ValueError as exc:
        message = str(exc)
        if "no trades" in message and req["strategy"].startswith("combo:"):
            raise RequestError(
                f"{message}. This combination's members never agreed on this "
                f"series. A consensus rule over two strategies that disagree by "
                f"design cannot produce trades; try a WEIGHTED or MAJORITY preset."
            ) from None
        raise RequestError(message) from None

    payload_out = report.as_dict()
    run_id = uuid4().hex
    if report.chart_frame is not None and report.chart_trades is not None:
        with _RUN_CACHE_LOCK:
            _RUN_CACHE[run_id] = CachedRun(
                report=report, frame=report.chart_frame, trades=report.chart_trades
            )
            while len(_RUN_CACHE) > _MAX_CACHED_RUNS:
                _RUN_CACHE.popitem(last=False)
    payload_out["run_id"] = run_id
    payload_out["disclaimer"] = (
        "Historical backtest on public data. Not a guarantee, and not evidence of "
        "future profitability."
    )
    logger.info(
        "tester: %s %s %s trades=%d expectancy=%.4f",
        req["market"],
        req["symbol"],
        req["timeframe"],
        report.trades,
        report.expectancy_r,
    )
    return payload_out


# ------------------------------------------------------------- trade charts


def _bounded_int(payload: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(payload.get(key, default))
    except (TypeError, ValueError):
        raise RequestError(f"{key} must be an integer") from None
    if not lo <= value <= hi:
        raise RequestError(f"{key} must be between {lo} and {hi}")
    return value


def _cached_run(run_id: str) -> CachedRun:
    with _RUN_CACHE_LOCK:
        cached = _RUN_CACHE.get(run_id)
        if cached is not None:
            _RUN_CACHE.move_to_end(run_id)
        return cached  # type: ignore[return-value]


def _report_frame(
    payload: dict[str, Any], *, data_root: Path, reports_dir: Path | None
) -> tuple[str, pd.DataFrame, dict[str, Any]]:
    if reports_dir is None:
        raise RequestError("reports directory is unavailable")
    stem = str(payload.get("report", "")).strip()
    if not stem or not _REPORT_STEM.fullmatch(stem) or ".." in stem:
        raise RequestError("report must be a simple report stem")
    reports_root = Path(reports_dir).resolve()
    path = (reports_root / f"{stem}_trades.csv").resolve()
    if not path.is_relative_to(reports_root) or not path.is_file():
        raise RequestError("trade report not found")
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        raise RequestError("trade report could not be read") from None
    if frame.empty:
        raise RequestError("trade report has no trades")
    parts = stem.split("_")
    if len(parts) < 3:
        raise RequestError("report filename does not identify market/symbol/timeframe")
    market, symbol, timeframe = parts[0], parts[1], parts[2]
    return stem, frame, {"market": market, "symbol": symbol, "timeframe": timeframe}


def trade_timeline(
    payload: dict[str, Any],
    *,
    data_root: Path,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Return one continuous candle series with every trade in a report marked."""
    if not isinstance(payload, dict):
        raise RequestError("request body must be a JSON object")
    target_bars = _bounded_int(payload, "target_bars", 600, 60, 3000)
    stem, frame_csv, meta = _report_frame(
        payload, data_root=data_root, reports_dir=reports_dir
    )
    only = payload.get("strategy")
    if isinstance(only, str) and only.strip():
        wanted = only.strip()
        frame_csv = frame_csv[frame_csv["strategy"].astype(str) == wanted]
        if frame_csv.empty:
            raise RequestError(f"no trades for strategy {wanted!r} in this report")
    try:
        frame = load_frame(data_root, meta["market"], meta["symbol"], meta["timeframe"])
    except DataNotFoundError as exc:
        raise RequestError(str(exc)) from None
    records = []
    for index, (_, row) in enumerate(frame_csv.iterrows()):
        records.append(
            trade_record(
                row,
                index,
                market=meta["market"],
                symbol=meta["symbol"],
                timeframe=meta["timeframe"],
                strategy=str(row.get("strategy", "") or ""),
                params=row.get("params", ""),
                equity_before=None,
                risk_pct=0.01,
            )
        )
    if not records:
        raise RequestError("trade report has no trades")
    try:
        result = build_timeline_payload(
            records,
            frame,
            market=meta["market"],
            symbol=meta["symbol"],
            timeframe=meta["timeframe"],
            target_bars=target_bars,
        )
    except ValueError as exc:
        raise RequestError(str(exc)) from None
    result["source"] = "report"
    result["report"] = stem
    return result


def trade_chart(
    payload: dict[str, Any],
    *,
    data_root: Path,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Return exact candles and recorded levels for one selected trade."""
    if not isinstance(payload, dict):
        raise RequestError("request body must be a JSON object")
    source = str(payload.get("source", "run"))
    context_bars = _bounded_int(payload, "context_bars", 20, 0, 200)
    index = _bounded_int(payload, "trade_index", -1, 0, 10_000_000)

    if source == "run":
        run_id = str(payload.get("run_id", ""))
        cached = _cached_run(run_id)
        if cached is None:
            raise RequestError("backtest run expired; run the backtest again")
        records = cached.report.trade_records
        if index >= len(records):
            raise RequestError("trade index out of range")
        row = cached.trades.iloc[index]
        result = build_chart_payload(
            records[index], row, cached.frame, context_bars=context_bars
        )
        result["source"] = "run"
        result["run_id"] = run_id
        return result

    if source == "report":
        stem, frame_csv, meta = _report_frame(
            payload, data_root=data_root, reports_dir=reports_dir
        )
        if index >= len(frame_csv):
            raise RequestError("trade index out of range")
        try:
            frame = load_frame(
                data_root, meta["market"], meta["symbol"], meta["timeframe"]
            )
        except DataNotFoundError as exc:
            raise RequestError(str(exc)) from None
        row = frame_csv.iloc[index]
        strategy = str(row.get("strategy", "") or "")
        params = row.get("params", "")
        record = trade_record(
            row,
            index,
            market=meta["market"],
            symbol=meta["symbol"],
            timeframe=meta["timeframe"],
            strategy=strategy,
            params=params,
            equity_before=None,
            risk_pct=0.01,
        )
        result = build_chart_payload(record, row, frame, context_bars=context_bars)
        result["source"] = "report"
        result["report"] = stem
        return result

    raise RequestError(f"unknown trade chart source {source!r}")


# --------------------------------------------------------------- catalog API


def catalog_search(payload: dict[str, Any], *, data_root: Path, limit: int = 200) -> dict[str, Any]:
    """Search the cached exchange listing. Read-only; no network per call.

    This is what the picker shows. Every entry comes from Bitget's own listing, so
    the set of addable symbols is the exchange's, not the caller's.
    """
    catalog = get_catalog(data_root)
    query = str(payload.get("query", ""))[:32]
    market = payload.get("market") or None
    asset_class = payload.get("asset_class") or None

    if market is not None and market not in {"SPOT", "USDT-FUTURES"}:
        raise RequestError(f"unsupported market {market!r}")
    if asset_class is not None and asset_class not in ASSET_CLASS_LABELS:
        raise RequestError(f"unsupported asset class {asset_class!r}")

    matches = catalog.search(
        query=query,
        market=market,
        asset_class=asset_class,
        limit=max(1, min(int(limit), 500)),
    )
    have = {(m, s, tf) for m, s, tf in available_series(data_root)}

    rows = []
    for entry in matches:
        row = entry.as_row()
        row["asset_label"] = ASSET_CLASS_LABELS.get(entry.asset_class, entry.asset_class)
        row["timeframes_local"] = sorted(
            tf for m, s, tf in have if m == entry.market and s == entry.symbol
        )
        rows.append(row)

    return {
        "fetched_at": catalog.fetched_at,
        "total": len(catalog.entries),
        "returned": len(rows),
        "counts": catalog.counts(),
        "entries": rows,
    }


def catalog_refresh(*, data_root: Path) -> dict[str, Any]:
    """Force a refresh from the exchange. Network read, cached to disk."""
    from bot.data.catalog import refresh

    catalog = refresh(data_root)
    return {
        "fetched_at": catalog.fetched_at,
        "total": len(catalog.entries),
        "counts": catalog.counts(),
    }
