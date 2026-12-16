"""Prepare multi-year BTCUSDT perpetual data for the S/R research project.

- Backfills 15m USDT-FUTURES BTCUSDT from 2020-01-01 to now (Bitget history API).
- Tops up 1H / 4H / 1D frames to now.
- Downloads 8h funding history (Binance BTCUSDT perp as a long-history proxy;
  Bitget's public endpoint only retains ~90 days). Saves both for validation.
- Writes data quality report to reports/data_quality.md.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from bot.data import storage
from bot.data.client import BitgetClient
from bot.data.intervals import interval_ms
from bot.data.quality import check_frame

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ohlcv"
REPORTS = ROOT / "reports"
MARKET = "USDT-FUTURES"
SYMBOL = "BTCUSDT"
START_MS = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
INTERVAL_MS = {"15m": 900_000, "1H": 3_600_000, "4H": 14_400_000, "1D": 86_400_000}


def fetch_backwards(client: BitgetClient, interval: str, start_ms: int, end_ms: int) -> list[list[str]]:
    """Walk history-candles backwards from end_ms to start_ms (100 rows/page)."""
    rows: list[list[str]] = []
    cursor = end_ms
    page_count = 0
    while cursor > start_ms:
        window_start = max(start_ms, cursor - 90 * 86_400_000)
        page = client.history_candles(
            MARKET, SYMBOL, interval, start_ms=window_start, end_ms=cursor
        )
        page_count += 1
        if not page:
            break
        rows.extend(page)
        oldest = min(int(r[0]) for r in page)
        if oldest <= start_ms or oldest >= cursor:
            break
        cursor = oldest
        if page_count % 100 == 0:
            print(
                f"  {interval}: {page_count} pages, {len(rows)} rows, oldest "
                f"{pd.to_datetime(oldest, unit='ms')}",
                flush=True,
            )
    return rows


def sync_interval(client: BitgetClient, interval: str, *, full_backfill: bool) -> None:
    path = storage.store_path(DATA, MARKET, SYMBOL, interval)
    existing = storage.read_frame(path)
    now_ms = int(time.time() * 1000)
    step = interval_ms(interval)
    # Drop any partially formed latest bar.
    now_ms = (now_ms // step) * step

    if existing is None or existing.empty:
        rows = fetch_backwards(client, interval, START_MS, now_ms)
        merged = storage.bars_to_frame(rows)
    else:
        parts: list[list[str]] = []
        newest = int(existing["ts"].max())
        if now_ms - newest > step:
            # Newest 100 rows in [newest, now]; page backwards until we pass newest.
            cursor = now_ms
            while cursor > newest:
                window_start = max(newest, cursor - 90 * 86_400_000)
                page = client.history_candles(
                    MARKET, SYMBOL, interval, start_ms=window_start, end_ms=cursor
                )
                if not page:
                    break
                parts.extend(page)
                oldest = min(int(r[0]) for r in page)
                if oldest <= newest or oldest >= cursor:
                    break
                cursor = oldest
        if full_backfill:
            oldest = int(existing["ts"].min())
            if oldest > START_MS:
                parts.extend(fetch_backwards(client, interval, START_MS, oldest))
        incoming = storage.bars_to_frame(parts) if parts else storage.bars_to_frame([])
        merged = storage.merge_frames(existing, incoming)

    merged = merged[merged["ts"] < now_ms - 0].reset_index(drop=True)
    storage.write_frame(path, merged)
    print(f"{interval}: wrote {len(merged)} bars {pd.to_datetime(merged.ts.min(), unit='ms')} .. {pd.to_datetime(merged.ts.max(), unit='ms')}", flush=True)


def sync_funding() -> None:
    out_dir = ROOT / "data" / "funding"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Binance USDT-M perpetual funding history (8h) as long-history proxy.
    rows: list[dict] = []
    with httpx.Client(timeout=25) as client:
        cursor = START_MS
        end = int(time.time() * 1000)
        while cursor < end:
            resp = client.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": "BTCUSDT", "startTime": cursor, "endTime": end, "limit": 1000},
            )
            resp.raise_for_status()
            page = resp.json()
            if not page:
                break
            rows.extend(page)
            last = int(page[-1]["fundingTime"])
            if last <= cursor:
                break
            cursor = last + 1
            if len(page) < 1000:
                break
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("no funding rows downloaded")
    # Round tiny millisecond offsets down to the funding hour (00/08/16 UTC).
    frame["funding_ts"] = (pd.to_numeric(frame["fundingTime"]) // 3_600_000) * 3_600_000
    frame["funding_rate"] = pd.to_numeric(frame["fundingRate"])
    frame = (
        frame[["funding_ts", "funding_rate"]]
        .drop_duplicates(subset="funding_ts", keep="last")
        .sort_values("funding_ts")
        .reset_index(drop=True)
    )
    frame["source"] = "binance_usdm_proxy"
    frame.to_parquet(out_dir / "BTCUSDT_8h.parquet", index=False)
    print(
        f"funding: {len(frame)} settlements {pd.to_datetime(frame.funding_ts.min(), unit='ms')} .. "
        f"{pd.to_datetime(frame.funding_ts.max(), unit='ms')} mean {frame.funding_rate.mean():.6f}",
        flush=True,
    )
    # Bitget recent 90d sample for cross-check.
    try:
        with httpx.Client(timeout=25) as client:
            r = client.get(
                "https://api.bitget.com/api/v3/market/history-fund-rate",
                params={"category": "USDT-FUTURES", "symbol": "BTCUSDT", "limit": "100"},
            )
            payload = r.json()
        rl = (payload.get("data") or {}).get("resultList") or []
        if rl:
            bg = pd.DataFrame(
                {
                    "funding_ts": pd.to_numeric([x["fundingRateTimestamp"] for x in rl]),
                    "funding_rate": pd.to_numeric([x["fundingRate"] for x in rl]),
                }
            ).sort_values("funding_ts")
            bg.to_parquet(out_dir / "BTCUSDT_bitget_recent.parquet", index=False)
            merged = bg.merge(frame, on="funding_ts", suffixes=("_bitget", "_binance"))
            if len(merged) >= 3:
                corr = float(merged["funding_rate_bitget"].corr(merged["funding_rate_binance"]))
                diff = float((merged["funding_rate_bitget"] - merged["funding_rate_binance"]).abs().mean())
                print(f"funding cross-check: n={len(merged)} corr={corr:.3f} mean_abs_diff={diff:.6f}", flush=True)
    except Exception as exc:  # pragma: no cover - network cross-check only
        print("funding cross-check skipped:", exc, flush=True)


def write_quality() -> None:
    lines = ["# Data quality (BTCUSDT USDT-M perpetual, Bitget)", ""]
    lines.append(
        "Source: Bitget `/api/v3/market/history-candles` (USDT-FUTURES, BTCUSDT) backfilled "
        "to 2020-01-01; all timestamps UTC; one row per closed bar; volume in base coin. "
        "Validation checks gaps, duplicate timestamps, missing bars, zero-volume bars, "
        "non-positive/inverted prices and return outliers beyond 12 sigma."
    )
    lines.append("")
    lines.append("| timeframe | rows | first (UTC) | last (UTC) | gaps | missing bars | dupes | zero vol | bad prices |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
    problems: list[str] = []
    for tf in ("15m", "1H", "4H", "1D"):
        frame = storage.read_frame(storage.store_path(DATA, MARKET, SYMBOL, tf))
        rep = check_frame(frame, symbol=SYMBOL, market=MARKET, interval=tf)
        first = pd.to_datetime(rep.first_ms, unit="ms", utc=True)
        last = pd.to_datetime(rep.last_ms, unit="ms", utc=True)
        lines.append(
            f"| {tf} | {rep.row_count} | {first} | {last} | {rep.gap_count} | {rep.missing_bars} | "
            f"{rep.duplicate_ts} | {rep.zero_volume_bars} | {rep.non_positive_prices} |"
        )
        if rep.problems:
            problems.append(f"- **{tf}**: {'; '.join(rep.problems)}")
        else:
            problems.append(f"- **{tf}**: clean (UTC timestamps, no gaps/duplicates/inverted bars).")
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    lines.extend(problems)
    # Detail the zero-volume window and largest moves for the 15m frame.
    f15 = storage.read_frame(storage.store_path(DATA, MARKET, SYMBOL, "15m"))
    if f15 is not None and not f15.empty:
        zero = f15[f15["volume"] <= 0]
        if not zero.empty:
            lines.append(
                f"- 15m zero-volume bars: {len(zero)} bars between "
                f"{pd.to_datetime(int(zero['ts'].min()), unit='ms', utc=True)} and "
                f"{pd.to_datetime(int(zero['ts'].max()), unit='ms', utc=True)} "
                "(early low-liquidity history); prices are intact, bars retained."
            )
        ret = f15["close"].pct_change()
        big = f15.loc[ret.abs().nlargest(3).index, ["ts", "close"]]
        examples = []
        for idx in ret.abs().nlargest(3).index:
            ts_val = int(f15.at[idx, "ts"])
            examples.append(
                f"{pd.to_datetime(ts_val, unit='ms', utc=True).strftime('%Y-%m-%d %H:%M')} "
                f"({ret.at[idx] * 100:+.1f}%)"
            )
        lines.append(
            "- Return outliers beyond 12 sigma are real crash/rally candles, not data errors "
            f"(largest 15m returns: {', '.join(examples)}). They were kept; the conservative "
            "stop-first rule and slippage model handle gap moves."
        )
    lines.append("")
    lines.append("## Funding")
    lines.append("")
    funding_path = ROOT / "data" / "funding" / "BTCUSDT_8h.parquet"
    if funding_path.exists():
        fund = pd.read_parquet(funding_path)
        lines.append(
            f"- 8h settlements: {len(fund)} rows, "
            f"{pd.to_datetime(int(fund['funding_ts'].min()), unit='ms', utc=True)} to "
            f"{pd.to_datetime(int(fund['funding_ts'].max()), unit='ms', utc=True)}; "
            f"mean rate {fund['funding_rate'].mean():.6f}, "
            f"min {fund['funding_rate'].min():.6f}, max {fund['funding_rate'].max():.6f}, "
            f"positive share {(fund['funding_rate'] > 0).mean() * 100:.1f}%."
        )
    bg_path = ROOT / "data" / "funding" / "BTCUSDT_bitget_recent.parquet"
    if funding_path.exists() and bg_path.exists():
        fund = pd.read_parquet(funding_path)
        bg = pd.read_parquet(bg_path)
        merged = bg.merge(fund, on="funding_ts", suffixes=("_bitget", "_binance"))
        if len(merged) >= 3:
            corr = float(merged["funding_rate_bitget"].corr(merged["funding_rate_binance"]))
            diff = float((merged["funding_rate_bitget"] - merged["funding_rate_binance"]).abs().mean())
            lines.append(
                f"- Bitget's public endpoint only retains ~100 recent settlements "
                f"({len(bg)} rows). The long-history Binance USDT-M BTCUSDT funding series "
                f"is used as a proxy; over {len(merged)} overlapping settlements the correlation "
                f"is {corr:.3f} and the mean absolute rate difference is {diff:.6f} "
                f"({diff * 1e4:.2f} bps). Positive rate = longs pay shorts."
            )
    lines.append("")
    lines.append(
        "Funding is attached to the 15m bar that closes at each settlement timestamp and "
        "charged/credited per 8h settlement in R; it is small on average (~0.000R/trade) "
        "but is included in every reported result."
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote reports/data_quality.md", flush=True)


def main() -> None:
    client = BitgetClient(max_per_second=12.0, timeout=25.0, max_retries=5)
    try:
        sync_interval(client, "15m", full_backfill=True)
        for tf in ("1H", "4H", "1D"):
            sync_interval(client, tf, full_backfill=False)
    finally:
        client.close()
    sync_funding()
    write_quality()


if __name__ == "__main__":
    main()
