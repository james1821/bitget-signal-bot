"""Dashboard state collection.

Turns the project's on-disk artefacts (registry, Parquet coverage, validation
reports) into one JSON-serialisable dict. Deliberately read-only: the dashboard
must never be able to trigger a scan, place an order, or mutate the registry.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bot.analytics.trade_chart import trade_record
from bot.data import storage
from bot.gate.registry import Registry
from bot.strategies import COMBOS, STRATEGIES

MAX_SIGNALS = 50


def _iso(ms: int | None) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M")


def coverage(root: Path) -> list[dict[str, Any]]:
    """Per-series depth and quality, computed straight from the Parquet tree."""
    from bot.data.quality import check_frame

    manifest = storage.read_manifest(root.parent)
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows

    for market_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for symbol_dir in sorted(p for p in market_dir.iterdir() if p.is_dir()):
            meta = manifest.get((market_dir.name, symbol_dir.name), {})
            session_gapped = bool(meta.get("is_reality")) or meta.get("asset_class") in {
                "tokenised_stock",
                "etf",
            }
            for parquet in sorted(symbol_dir.glob("*.parquet")):
                frame = storage.read_frame(parquet)
                report = check_frame(
                    frame,
                    symbol=symbol_dir.name,
                    market=market_dir.name,
                    interval=parquet.stem,
                    session_gapped=session_gapped,
                )
                rows.append(
                    {
                        "market": report.market,
                        "symbol": report.symbol,
                        "interval": report.interval,
                        "bars": report.row_count,
                        "first": _iso(report.first_ms),
                        "last": _iso(report.last_ms),
                        "days": round(report.span_days, 1),
                        "gaps": report.gap_count,
                        "missing": report.missing_bars,
                        "dupes": report.duplicate_ts,
                        "zero_vol": report.zero_volume_bars,
                        "outliers": report.outlier_bars,
                        "session_gapped": session_gapped,
                    }
                )
    return rows


def _parse_summary(path: Path) -> dict[str, str]:
    """Read the summary CSV as raw strings.

    ``dtype=str`` is essential: pandas would otherwise coerce "79" to 79.0 and the
    dashboard would display "79.0 trades", which is wrong and looks unpolished.
    """
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return {}
    if "metric" not in frame.columns or "value" not in frame.columns:
        return {}
    return {
        str(row["metric"]): str(row["value"])
        for _, row in frame.iterrows()
        if str(row["metric"]).strip()
    }


def _equity_points(trades_csv: Path, limit: int = 400) -> list[float]:
    """Cumulative R over the out-of-sample trade record.

    Cumulative R is used rather than compounded equity because it needs no
    position-sizing assumption, so the curve cannot imply a return the strategy
    never claimed.
    """
    try:
        frame = pd.read_csv(trades_csv)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return []
    if "r_multiple" not in frame.columns:
        return []
    values = frame["r_multiple"].dropna().to_numpy(dtype="float64")
    if values.size == 0:
        return []
    curve = values.cumsum().tolist()
    if len(curve) > limit:
        step = max(1, len(curve) // limit)
        curve = curve[::step]
    return [round(float(v), 4) for v in curve]


def reports(reports_dir: Path) -> list[dict[str, Any]]:
    if not reports_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(reports_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file() or path.name == ".gitkeep":
            continue
        stat = path.stat()
        out.append(
            {
                "name": path.name,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": datetime.fromtimestamp(stat.st_mtime, UTC).strftime("%Y-%m-%d %H:%M"),
                "kind": path.suffix.lstrip("."),
            }
        )
    return out


def latest_validation(reports_dir: Path) -> dict[str, Any] | None:
    """Newest validation run, with its gate-relevant numbers and equity curve."""
    if not reports_dir.exists():
        return None
    summaries = sorted(
        reports_dir.glob("*_summary.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not summaries:
        return None
    summary_path = summaries[0]
    stem = summary_path.name.removesuffix("_summary.csv")
    metrics = _parse_summary(summary_path)
    return {
        "stem": stem,
        "html": f"{stem}.html",
        "metrics": metrics,
        "equity": _equity_points(reports_dir / f"{stem}_trades.csv"),
        "modified": datetime.fromtimestamp(summary_path.stat().st_mtime, UTC).strftime(
            "%Y-%m-%d %H:%M"
        ),
    }


def trade_history(reports_dir: Path) -> list[dict[str, Any]]:
    """Trade records from every persisted validation report, read-only.

    Each record keeps its report stem and row index so the chart endpoint can
    reload the exact same row and the exact local candles around it.
    """
    if not reports_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    paths = sorted(
        reports_dir.glob("*_trades.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in paths:
        stem = path.name.removesuffix("_trades.csv")
        parts = stem.split("_")
        if len(parts) < 3:
            continue
        market, symbol, timeframe = parts[0], parts[1], parts[2]
        try:
            frame = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            continue
        if frame.empty:
            continue
        for index, (_, row) in enumerate(frame.iterrows()):
            strategy = str(row.get("strategy", "") or "")
            record = trade_record(
                row,
                index,
                market=market,
                symbol=symbol,
                timeframe=timeframe,
                strategy=strategy,
                params=row.get("params", ""),
                equity_before=None,
                risk_pct=0.01,
            )
            record["source"] = "report"
            record["report"] = stem
            out.append(record)
    return out


def build_state(*, registry_url: str, data_root: Path, reports_dir: Path) -> dict[str, Any]:
    registry = Registry(url=registry_url)

    strategies: list[dict[str, Any]] = []
    for row in registry.all_strategies(limit=200):
        payload = asdict(row)
        payload["valid_until"] = row.valid_until.strftime("%Y-%m-%d %H:%M")
        payload["is_live"] = bool(row.is_live)
        strategies.append(payload)

    signals = [
        {
            "sent_at": s.sent_at.strftime("%Y-%m-%d %H:%M"),
            "symbol": s.symbol,
            "timeframe": s.timeframe,
            "side": s.side,
            "entry": s.entry_price,
            "stop": s.stop_price,
            "target": s.target_price,
            "dry_run": bool(s.dry_run),
            "outcome": s.outcome,
        }
        for s in registry.recent_signals(limit=MAX_SIGNALS)
    ]

    live = [s for s in strategies if s["is_live"]]
    counts: dict[str, int] = {}
    for row in strategies:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    series = coverage(data_root)
    history = trade_history(reports_dir)
    catalog: list[dict[str, Any]] = []
    for cls in STRATEGIES.values():
        entry = cls.catalog_entry()
        if hasattr(cls, "methodology"):
            entry["methodology"] = cls.methodology()
        matched = [row for row in strategies if row["strategy"] == cls.name]
        if matched:
            live_rows = [row for row in matched if row["is_live"]]
            entry["gate_status"] = "approved" if live_rows else matched[0]["status"]
            entry["gate_note"] = f"{len(matched)} registry row(s)"
        else:
            entry["gate_status"] = "not_validated"
            entry["gate_note"] = "no gate-approved row"
        entry["trade_history_count"] = sum(
            1 for record in history if record.get("strategy") == cls.name
        )
        catalog.append(entry)
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "strategy_catalog": catalog,
        "counts": {
            "live": len(live),
            "total": len(strategies),
            "signals": len(signals),
            "series": len(series),
            "bars": sum(s["bars"] for s in series),
        },
        "status_counts": counts,
        "strategies": strategies,
        # The tester's dropdown is built from this catalogue on every render.
        # Without it, a refresh (or a finished download) re-rendered the page
        # with an empty strategy select: the hard-coded list was gone, and the
        # replacement only existed in the first paint.
        "strategy_names": list(STRATEGIES),
        "strategy_combos": [f"combo:{name}" for name in COMBOS],
        "signals": signals,
        "data": series,
        "reports": reports(reports_dir),
        "validation": latest_validation(reports_dir),
        "trade_history": history,
    }


def dumps(state: dict[str, Any]) -> str:
    return json.dumps(state, indent=2, default=str)
