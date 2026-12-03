"""Loading stored OHLCV for backtesting, with funding joined for perpetuals."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bot.data import storage


class DataNotFoundError(FileNotFoundError):
    """Raised when a requested series has not been synced yet."""


def load_frame(root: Path, market: str, symbol: str, interval: str) -> pd.DataFrame:
    path = storage.store_path(root, market, symbol, interval)
    frame = storage.read_frame(path)
    if frame is None or frame.empty:
        raise DataNotFoundError(
            f"no stored data for {market}/{symbol} {interval}. "
            f"Run: bot data sync --symbol {symbol} --timeframe {interval}"
        )
    return frame.reset_index(drop=True)


def available_series(root: Path) -> list[tuple[str, str, str]]:
    """Enumerate (market, symbol, interval) triples present on disk."""
    root = Path(root)
    if not root.exists():
        return []
    out: list[tuple[str, str, str]] = []
    for market_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if market_dir.name == storage.MANIFEST_NAME:
            continue
        for symbol_dir in sorted(p for p in market_dir.iterdir() if p.is_dir()):
            for parquet in sorted(symbol_dir.glob("*.parquet")):
                out.append((market_dir.name, symbol_dir.name, parquet.stem))
    return out


def is_perp(market: str) -> bool:
    return market != "SPOT"


def apply_warmup(frame: pd.DataFrame, warmup: int) -> pd.DataFrame:
    """Drop the leading bars used only to warm up indicators.

    Trimming the frame (rather than letting strategies emit NaN) means metrics
    and exposure are computed over the tradable period, which is what a user
    means by "the backtest period".
    """
    if warmup <= 0 or len(frame) <= warmup:
        return frame.reset_index(drop=True)
    return frame.iloc[warmup:].reset_index(drop=True)
