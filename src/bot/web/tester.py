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
from datetime import date
from pathlib import Path
from typing import Any

from bot.analytics.report import run_report
from bot.backtest.costs import Costs
from bot.backtest.data import DataNotFoundError, available_series, load_frame
from bot.data.catalog import ASSET_CLASS_LABELS, get_catalog
from bot.strategies import COMBOS, STRATEGIES, get_strategy
from bot.strategies.base import RiskParams

logger = logging.getLogger(__name__)

MAX_EQUITY = 10_000_000.0
MIN_EQUITY = 10.0
MAX_RISK_PCT = 0.20


class RequestError(ValueError):
    """Invalid tester input. Reported to the browser as a 400."""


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

    return {
        "strategy": strategy,
        "market": market,
        "timeframe": timeframe,
        "symbol": symbol,
        "params": params,
        "equity": _num(payload, "equity", 1000.0, lo=MIN_EQUITY, hi=MAX_EQUITY),
        "risk_pct": _num(payload, "risk_pct", 0.01, lo=0.0001, hi=MAX_RISK_PCT),
        "stop_atr": _num(payload, "stop_atr", 2.0, lo=0.1, hi=50.0),
        "take_profit_atr": _num(payload, "take_profit_atr", 4.0, lo=0.1, hi=100.0),
        "max_holding_bars": int(_num(payload, "max_holding_bars", 48, lo=1, hi=5000)),
        "atr_n": int(_num(payload, "atr_n", 14, lo=2, hi=200)),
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

    risk = RiskParams(
        atr_n=req["atr_n"],
        stop_atr=req["stop_atr"],
        take_profit_atr=req["take_profit_atr"],
        max_holding_bars=req["max_holding_bars"],
    )
    # Funding is charged only on perpetual data, matching the rest of the project.
    costs = Costs(
        taker_fee_bps=req["fee_bps"],
        maker_fee_bps=req["fee_bps"],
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
