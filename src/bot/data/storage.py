"""OHLCV normalisation and Parquet storage.

Storage layout: data/ohlcv/<MARKET>/<SYMBOL>/<interval>.parquet

Timestamps are kept as epoch milliseconds (`ts`) rather than naive datetimes on
purpose. Bitget's 1D candles were observed to be non-UTC-midnight aligned, so
converting through a naive local datetime would silently shift bars and corrupt
any later time-based join.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

COLUMNS = ["ts", "open", "high", "low", "close", "volume", "turnover"]

MANIFEST_NAME = "instruments.json"


def bars_to_frame(rows: list[list[str]]) -> pd.DataFrame:
    """Convert raw API candle rows into a typed, de-duplicated, ascending frame.

    Raw rows are [ts, open, high, low, close, baseVol, quoteVol]; older responses
    may carry a 7th/8th column, which is ignored.
    """
    if not rows:
        return pd.DataFrame(
            {c: pd.Series(dtype="int64" if c == "ts" else "float64") for c in COLUMNS}
        )

    frame = pd.DataFrame([r[:7] for r in rows], columns=COLUMNS)
    frame["ts"] = pd.to_numeric(frame["ts"], errors="coerce").astype("int64")
    for col in COLUMNS[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")

    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame.sort_values("ts", kind="stable")
    frame = frame.drop_duplicates(subset="ts", keep="last")
    return frame.reset_index(drop=True)


def frame_to_bars(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[COLUMNS].copy()


def store_path(root: Path, market: str, symbol: str, interval: str) -> Path:
    return Path(root) / market / symbol / f"{interval}.parquet"


def read_frame(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if frame.empty:
        return frame
    frame["ts"] = frame["ts"].astype("int64")
    return frame.sort_values("ts", kind="stable").reset_index(drop=True)


def write_frame(path: Path, frame: pd.DataFrame) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.sort_values("ts", kind="stable").reset_index(drop=True)
    out.to_parquet(path, index=False, compression="snappy")
    return path


def merge_frames(existing: pd.DataFrame | None, incoming: pd.DataFrame) -> pd.DataFrame:
    """Union two frames, keeping the newest value for a duplicated timestamp.

    Re-fetching a partially formed final candle is normal during incremental
    sync; keeping the newest row lets a later sync correct it.
    """
    if existing is None or existing.empty:
        return incoming.reset_index(drop=True)
    if incoming.empty:
        return existing.reset_index(drop=True)
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values("ts", kind="stable")
    combined = combined.drop_duplicates(subset="ts", keep="last")
    return combined.reset_index(drop=True)


def write_manifest(data_root: Path, instruments: list[Any]) -> Path:
    """Persist discovered instrument metadata next to the OHLCV tree.

    Kept because the coverage report must know which symbols are tokenised
    stocks (exchange-session gaps are expected for those) without re-calling the
    API or guessing from symbol names.
    """
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    path = data_root / MANIFEST_NAME
    payload = [inst.as_row() for inst in instruments]
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_manifest(data_root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load the instrument manifest keyed by (market, symbol)."""
    path = Path(data_root) / MANIFEST_NAME
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return {(row["market"], row["symbol"]): row for row in payload if "market" in row}
