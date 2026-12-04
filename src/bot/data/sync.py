"""OHLCV synchronisation: incremental download with correct backfill paging.

Endpoint behaviour, verified live against the v3 API
----------------------------------------------------
Both endpoints cap a request at a **90-day span**, but they differ sharply:

* ``/api/v3/market/history-candles`` 100 rows/page, serves ALL history, any age
* ``/api/v3/market/candles``          1000 rows/page, but only a ROLLING ~90-day
                                     window; asking for anything older returns
                                     an empty list with a success code

That asymmetry caused a real, silent data-loss bug: using ``candles`` to fill the
"recent" part of a backfill returned nothing for older ranges, and an early
version of this module lost ~22 bars per year. Backfill therefore uses
``history-candles`` exclusively, walking **backwards**: each page returns the
newest rows in its window, so the next request ends just before the oldest row
received. ``candles`` is used only for cheap incremental top-ups near "now".

A second quirk: spans wider than a few days can return only a partial slice of
an old window (14 of 43 bars observed for 2018), so pages are requested against a
wide start and then narrowed by cursor rather than trusting the requested span.

Look-ahead note: the newest candle is usually still forming. Bars whose close
time is not yet in the past relative to ``now_ms`` are always dropped, so stored
history only ever contains completed bars.
"""

from __future__ import annotations

import logging
from pathlib import Path

from bot.data import storage
from bot.data.client import HISTORY_MAX_SPAN_MS, BitgetClient
from bot.data.intervals import interval_ms, supports_reality
from bot.data.symbols import Instrument

logger = logging.getLogger(__name__)

DAY_MS = 86_400_000


class SyncResult:
    __slots__ = (
        "first_ms",
        "interval",
        "last_ms",
        "market",
        "pages",
        "rows_added",
        "rows_after",
        "rows_before",
        "skipped_reason",
        "symbol",
        "truncated",
    )

    def __init__(self, market: str, symbol: str, interval: str) -> None:
        self.market = market
        self.symbol = symbol
        self.interval = interval
        self.rows_before = 0
        self.rows_added = 0
        self.rows_after = 0
        self.first_ms: int | None = None
        self.last_ms: int | None = None
        self.skipped_reason: str | None = None
        self.pages = 0
        self.truncated = False

    @property
    def ok(self) -> bool:
        return self.skipped_reason is None

    def __repr__(self) -> str:
        if self.skipped_reason:
            return f"SyncResult({self.symbol} {self.interval}: skipped {self.skipped_reason!r})"
        note = " TRUNCATED" if self.truncated else ""
        return (
            f"SyncResult({self.symbol} {self.interval}: +{self.rows_added} bars, "
            f"{self.rows_after} total, {self.pages} pages{note})"
        )


def completed_bars(frame, *, interval: str, now_ms: int):
    """Drop bars that have not finished closing as of ``now_ms``.

    A bar opened at t closes at t + interval. If that close is still in the
    future the bar is partially formed and must not be treated as history.
    """
    if frame.empty:
        return frame
    cutoff = now_ms - interval_ms(interval)
    return frame.loc[frame["ts"] <= cutoff].reset_index(drop=True)


def _fetch_backwards(
    client: BitgetClient,
    instrument: Instrument,
    interval: str,
    *,
    start_ms: int,
    end_ms: int,
    max_pages: int,
    result: SyncResult,
) -> list[list[str]]:
    """Page ``history-candles`` backwards from ``end_ms`` down to ``start_ms``.

    Each request is clamped to a 90-day span. Because the API returns the newest
    rows in the window, the next request ends at the oldest row just received.
    """
    rows: list[list[str]] = []
    cursor_end = end_ms

    for _ in range(max_pages):
        window_start = max(start_ms, cursor_end - HISTORY_MAX_SPAN_MS)
        if cursor_end <= start_ms:
            break

        page = client.history_candles(
            instrument.market.value,
            instrument.symbol,
            interval,
            start_ms=window_start,
            end_ms=cursor_end,
        )
        result.pages += 1

        if not page:
            # No data this far back: this is the true beginning of history.
            break

        rows.extend(page)
        oldest = min(int(row[0]) for row in page)

        if oldest <= start_ms:
            break
        if oldest >= cursor_end:
            # No forward progress would spin forever; stop rather than loop.
            logger.warning(
                "%s %s %s: history paging made no progress at %s",
                instrument.market.value,
                instrument.symbol,
                interval,
                oldest,
            )
            break
        # The API's endTime is EXCLUSIVE: asking end=04:00 returns rows strictly
        # before it. So resume at `oldest` itself, not oldest - step; stepping a
        # whole bar back skipped exactly one bar per page (one gap per ~16 days,
        # 177 gaps over 178 pages in observed data).
        cursor_end = oldest
    else:
        result.truncated = True
        logger.warning(
            "%s %s %s: hit max_pages=%d while backfilling; history may be incomplete",
            instrument.market.value,
            instrument.symbol,
            interval,
            max_pages,
        )

    return rows


def sync_symbol(
    client: BitgetClient,
    instrument: Instrument,
    interval: str,
    *,
    root: Path,
    now_ms: int,
    backfill_days: int | None,
    max_pages: int = 400,
) -> SyncResult:
    """Incrementally sync one instrument/interval into Parquet."""
    result = SyncResult(instrument.market.value, instrument.symbol, interval)

    if instrument.is_tokenised_stock and not supports_reality(interval):
        result.skipped_reason = f"reality symbols do not support interval {interval}"
        return result

    path = storage.store_path(root, instrument.market.value, instrument.symbol, interval)
    existing = storage.read_frame(path)
    result.rows_before = 0 if existing is None else len(existing)

    # Oldest bar the requested window stays open at. Without an explicit
    # backfill_days we ask for effectively "as deep as the API has"; the walk
    # stops early on the first empty page, so this bound is never the constraint.
    floor_ms = now_ms - 4000 * DAY_MS
    if backfill_days is not None:
        floor_ms = now_ms - backfill_days * DAY_MS
    if instrument.launch_ms is not None:
        floor_ms = max(floor_ms, instrument.launch_ms)

    if existing is not None and not existing.empty:
        # Resume from the newest stored bar so a partially stored bar can be
        # corrected; merge() keeps the newest value per timestamp.
        fetch_from = int(existing["ts"].max())
    else:
        fetch_from = floor_ms

    fetched: list[list[str]] = []

    # One code path for the whole range, paging BACKWARDS from now.
    #
    # Two earlier versions were wrong here, both in ways that only show on fine
    # timeframes:
    #   1. Using the `candles` endpoint for the recent tail. It is capped at 1000
    #      rows, which is ~2.7 years of daily bars (invisible) but only ~10 days of
    #      15m bars, leaving a 79.6-day hole in 15m BTC.
    #   2. Walking FORWARD in 90-day windows. history-candles returns the NEWEST
    #      rows in a window, so a window holding 540 bars yields only its last 100
    #      and a forward cursor jumps past everything it did not return.
    # Backward paging handles both, because the next window always continues from
    # the oldest row actually received.
    if fetch_from < now_ms:
        fetched.extend(
            _fetch_backwards(
                client,
                instrument,
                interval,
                start_ms=max(fetch_from, floor_ms),
                end_ms=now_ms,
                max_pages=max_pages,
                result=result,
            )
        )

    if not fetched:
        result.rows_after = result.rows_before
        if existing is not None and not existing.empty:
            result.first_ms = int(existing["ts"].min())
            result.last_ms = int(existing["ts"].max())
        return result

    incoming = storage.bars_to_frame(fetched)
    incoming = completed_bars(incoming, interval=interval, now_ms=now_ms)
    merged = storage.merge_frames(existing, incoming)
    merged = completed_bars(merged, interval=interval, now_ms=now_ms)

    result.first_ms = int(merged["ts"].min()) if not merged.empty else None
    result.last_ms = int(merged["ts"].max()) if not merged.empty else None

    unchanged = (
        existing is not None
        and len(existing) == len(merged)
        and existing.reset_index(drop=True).equals(merged.reset_index(drop=True))
    )
    if unchanged:
        result.rows_after = result.rows_before
        return result

    storage.write_frame(path, merged)
    result.rows_after = len(merged)
    result.rows_added = result.rows_after - result.rows_before
    return result
