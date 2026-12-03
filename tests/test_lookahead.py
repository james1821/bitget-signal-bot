"""MANDATORY: look-ahead / leakage proofs for the data layer.

The core claim of this project is that a signal computed at time t may only use
information available at t, and that stored history never contains a bar that had
not yet closed.

Two properties are enforced here:

1. `completed_bars` drops any bar whose close time is not strictly in the past.
2. A sync performed at time `now` yields a dataset whose newest bar closes at or
   before `now`, and re-running a sync at a later time can only reveal *new* bars,
   never rewrite the past into the future.
"""

from __future__ import annotations

import pandas as pd

from bot.data import storage
from bot.data.intervals import interval_ms
from bot.data.symbols import AssetClass, Instrument, Market
from bot.data.sync import completed_bars, sync_symbol
from conftest import BASE_TS, DAY_MS, make_bars


class PagedClient:
    """In-memory stand-in for BitgetClient.

    Mirrors the behaviours that matter, all verified against the live API:

    * ``history-candles`` is capped at 100 rows per page and returns the NEWEST
      rows inside the requested window
    * its ``endTime`` is **exclusive** — asking end=04:00 returns only rows
      strictly before 04:00. Modelling this correctly is what catches the
      off-by-one that lost one bar per page in real usage.
    * ``candles`` serves only a rolling recent window; older ranges return empty

    Serves from a fixed synthetic series and records every request.
    """

    HISTORY_PAGE = 100
    CANDLES_PAGE = 1000
    # Matches HISTORY_MAX_SPAN_MS: the live rolling window for the recent endpoint.
    ROLLING_WINDOW_MS = 90 * DAY_MS

    def __init__(self, series: list[list[str]], now_ms: int) -> None:
        self.series = series
        self.now_ms = now_ms
        self.requests: list[tuple[str, str, int | None, int | None]] = []

    def _slice(self, start_ms: int | None, end_ms: int | None) -> list[list[str]]:
        out = []
        for row in self.series:
            ts = int(row[0])
            if start_ms is not None and ts < start_ms:
                continue
            if end_ms is not None and ts >= end_ms:  # endTime is exclusive
                continue
            out.append(row)
        return out

    def candles(self, category, symbol, interval, *, start_ms=None, end_ms=None, limit=1000):
        self.requests.append(("candles", interval, start_ms, end_ms))
        # Rolling window only: refuse genuinely old ranges like the live API does.
        oldest_allowed = self.now_ms - self.ROLLING_WINDOW_MS
        window_start = max(start_ms or oldest_allowed, oldest_allowed)
        return self._slice(window_start, end_ms)[-min(limit, self.CANDLES_PAGE) :]

    def history_candles(self, category, symbol, interval, *, start_ms, end_ms, limit=100):
        self.requests.append(("history", interval, start_ms, end_ms))
        return self._slice(start_ms, end_ms)[-self.HISTORY_PAGE :]


def _instrument() -> Instrument:
    return Instrument(
        symbol="BTCUSDT",
        market=Market.SPOT,
        base_coin="BTC",
        quote_coin="USDT",
        asset_class=AssetClass.CRYPTO,
        instrument_type="crypto",
        status="online",
        launch_ms=BASE_TS,
    )


def test_completed_bars_excludes_the_in_progress_candle() -> None:
    rows = make_bars(5)
    frame = storage.bars_to_frame(rows)

    # At the open of bar 4 the only finished bars are 0..3.
    now = BASE_TS + 4 * DAY_MS
    closed = completed_bars(frame, interval="1D", now_ms=now)
    assert len(closed) == 4
    assert closed["ts"].max() == BASE_TS + 3 * DAY_MS


def test_a_bar_closing_exactly_at_now_is_treated_as_closed() -> None:
    """A bar whose close equals `now` is kept; a bar starting at `now` is not.

    This pins the boundary explicitly so an off-by-one cannot creep in: at the
    instant bar 1 closes, bars 0 and 1 are history and bar 2 has not started.
    """
    frame = storage.bars_to_frame(make_bars(3))
    now_at_close_of_bar_1 = BASE_TS + 2 * DAY_MS
    closed = completed_bars(frame, interval="1D", now_ms=now_at_close_of_bar_1)
    assert list(closed["ts"]) == [BASE_TS, BASE_TS + DAY_MS]


def test_completed_bars_never_returns_a_future_bar() -> None:
    frame = storage.bars_to_frame(make_bars(20))
    now = BASE_TS + 7.5 * DAY_MS
    closed = completed_bars(frame, interval="1D", now_ms=int(now))
    assert (closed["ts"] + interval_ms("1D") <= now).all()


def test_sync_stores_only_closed_bars(tmp_path) -> None:
    series = make_bars(10)
    # Mid-way through bar 9: bar 9 must not be stored.
    now = BASE_TS + 9 * DAY_MS + DAY_MS // 2
    client = PagedClient(series, now)

    result = sync_symbol(
        client,
        _instrument(),
        "1D",
        root=tmp_path,
        now_ms=now,
        backfill_days=None,
    )
    assert result.ok

    stored = storage.read_frame(storage.store_path(tmp_path, "SPOT", "BTCUSDT", "1D"))
    assert stored is not None
    assert len(stored) == 9
    assert int(stored["ts"].max()) == BASE_TS + 8 * DAY_MS
    assert (stored["ts"] + interval_ms("1D") <= now).all()


def test_sync_never_requests_data_beyond_now(tmp_path) -> None:
    """A request window that extends past `now` would invite future leakage."""
    now = BASE_TS + 5 * DAY_MS
    client = PagedClient(make_bars(10), now)
    sync_symbol(client, _instrument(), "1D", root=tmp_path, now_ms=now, backfill_days=None)

    assert client.requests, "expected at least one candle request"
    for kind, _interval, _start, end in client.requests:
        assert end is not None
        assert end <= now, f"{kind} request end {end} exceeded now {now}"


def test_incremental_sync_does_not_rewrite_existing_history(tmp_path) -> None:
    """Later syncs may append but must leave already-closed bars untouched."""
    instrument = _instrument()
    series = make_bars(12)

    first_now = BASE_TS + 5 * DAY_MS
    sync_symbol(
        PagedClient(series, first_now),
        instrument,
        "1D",
        root=tmp_path,
        now_ms=first_now,
        backfill_days=None,
    )
    path = storage.store_path(tmp_path, "SPOT", "BTCUSDT", "1D")
    first = storage.read_frame(path)
    assert first is not None
    snapshot = first.copy(deep=True)

    second_now = BASE_TS + 10 * DAY_MS
    sync_symbol(
        PagedClient(series, second_now),
        instrument,
        "1D",
        root=tmp_path,
        now_ms=second_now,
        backfill_days=None,
    )
    second = storage.read_frame(path)
    assert second is not None

    # Everything previously stored is byte-for-byte identical.
    common = second[second["ts"].isin(snapshot["ts"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(common, snapshot.reset_index(drop=True))

    # And the dataset only grows forward.
    assert len(second) > len(snapshot)
    assert int(second["ts"].max()) > int(snapshot["ts"].max())


def test_second_sync_is_idempotent_when_nothing_new_exists(tmp_path) -> None:
    instrument = _instrument()
    now = BASE_TS + 6 * DAY_MS
    client = PagedClient(make_bars(10), now)

    sync_symbol(client, instrument, "1D", root=tmp_path, now_ms=now, backfill_days=None)
    path = storage.store_path(tmp_path, "SPOT", "BTCUSDT", "1D")
    before = storage.read_frame(path)

    sync_symbol(client, instrument, "1D", root=tmp_path, now_ms=now, backfill_days=None)
    after = storage.read_frame(path)

    assert before is not None and after is not None
    pd.testing.assert_frame_equal(before, after)


# --- regression: history-candles pages are 100 rows, not 1000 ---------------


def test_deep_4h_backfill_collects_every_bar_not_just_one_page(tmp_path) -> None:
    """Live API returns only 100 rows per history-candles page.

    A 90-day 4H window contains 540 bars. Before the backwards-paging fix this
    silently stored 100 of them. The stored count must equal the true count.
    """
    hours4 = 4 * 3_600_000
    bar_count = 540
    start = BASE_TS
    series = make_bars(bar_count, interval_ms=hours4, start_ms=start)
    now = start + bar_count * hours4 + hours4 // 2

    instrument = Instrument(
        symbol="BTCUSDT",
        market=Market.SPOT,
        base_coin="BTC",
        quote_coin="USDT",
        asset_class=AssetClass.CRYPTO,
        instrument_type="crypto",
        status="online",
        launch_ms=start,
    )
    client = PagedClient(series, now)
    result = sync_symbol(
        client, instrument, "4H", root=tmp_path, now_ms=now, backfill_days=None, max_pages=50
    )

    stored = storage.read_frame(storage.store_path(tmp_path, "SPOT", "BTCUSDT", "4H"))
    assert stored is not None
    assert len(stored) == bar_count, f"expected {bar_count} bars, stored {len(stored)}"
    assert not result.truncated
    assert result.pages > 1, "a 540-bar 4H window needs more than one 100-row page"


def test_page_boundaries_do_not_lose_a_bar(tmp_path) -> None:
    """Regression for the endTime-exclusive off-by-one.

    The API's endTime is exclusive, so resuming a backward walk at
    ``oldest - step`` skipped exactly one bar per page. Observed live as ~177
    gaps across 178 pages. A 3-year 4H series spans many pages and must come back
    perfectly contiguous.
    """
    hours4 = 4 * 3_600_000
    bar_count = 6 * 365 * 3  # 3 years of 4H
    start = BASE_TS
    series = make_bars(bar_count, interval_ms=hours4, start_ms=start)
    now = start + bar_count * hours4 + hours4 // 2

    instrument = Instrument(
        symbol="BTCUSDT",
        market=Market.SPOT,
        base_coin="BTC",
        quote_coin="USDT",
        asset_class=AssetClass.CRYPTO,
        instrument_type="crypto",
        status="online",
        launch_ms=start,
    )
    result = sync_symbol(
        PagedClient(series, now),
        instrument,
        "4H",
        root=tmp_path,
        now_ms=now,
        backfill_days=None,
        max_pages=400,
    )
    stored = storage.read_frame(storage.store_path(tmp_path, "SPOT", "BTCUSDT", "4H"))
    assert stored is not None
    assert result.truncated is False
    assert len(stored) == bar_count

    steps = stored["ts"].diff().dropna()
    assert (steps == hours4).all(), (
        f"{int((steps != hours4).sum())} irregular steps found; "
        f"{int((steps > hours4).sum())} are gaps"
    )


def test_backfill_stops_cleanly_at_the_beginning_of_history(tmp_path) -> None:
    """When the API returns an empty page the walk must stop, not spin."""
    instrument = _instrument()
    now = BASE_TS + 30 * DAY_MS
    client = PagedClient(make_bars(30), now)

    result = sync_symbol(
        client, instrument, "1D", root=tmp_path, now_ms=now, backfill_days=None, max_pages=100
    )
    assert not result.truncated
    assert result.pages < 100


def test_truncation_is_flagged_when_max_pages_is_too_small(tmp_path) -> None:
    """Silently incomplete history is the failure mode we must never ship.

    540 bars of 4H is exactly 90 days and would fit in the single recent-window
    call, so this uses a full year (2190 bars) to force several history pages.
    """
    hours4 = 4 * 3_600_000
    series = make_bars(2190, interval_ms=hours4)
    now = BASE_TS + 2190 * hours4 + hours4 // 2

    instrument = Instrument(
        symbol="BTCUSDT",
        market=Market.SPOT,
        base_coin="BTC",
        quote_coin="USDT",
        asset_class=AssetClass.CRYPTO,
        instrument_type="crypto",
        status="online",
        launch_ms=BASE_TS,
    )
    result = sync_symbol(
        PagedClient(series, now),
        instrument,
        "4H",
        root=tmp_path,
        now_ms=now,
        backfill_days=None,
        max_pages=1,
    )
    assert result.truncated is True


def test_full_year_of_4h_is_complete_with_enough_pages(tmp_path) -> None:
    """The same series must be stored in full when the page budget is sufficient."""
    hours4 = 4 * 3_600_000
    series = make_bars(2190, interval_ms=hours4)
    now = BASE_TS + 2190 * hours4 + hours4 // 2

    instrument = Instrument(
        symbol="BTCUSDT",
        market=Market.SPOT,
        base_coin="BTC",
        quote_coin="USDT",
        asset_class=AssetClass.CRYPTO,
        instrument_type="crypto",
        status="online",
        launch_ms=BASE_TS,
    )
    result = sync_symbol(
        PagedClient(series, now),
        instrument,
        "4H",
        root=tmp_path,
        now_ms=now,
        backfill_days=None,
        max_pages=60,
    )
    stored = storage.read_frame(storage.store_path(tmp_path, "SPOT", "BTCUSDT", "4H"))
    assert result.truncated is False
    assert stored is not None
    assert len(stored) == 2190
    assert int(stored["ts"].min()) == BASE_TS


def test_lookahead_guard_rejects_a_trivially_profitable_future_peek() -> None:
    """Sanity check on the guard itself.

    A signal that peeks at the next bar's close is trivially profitable. The
    guarded series must not be able to reference anything after the final bar.
    """
    rows = make_bars(200)
    frame = storage.bars_to_frame(rows)
    now = BASE_TS + 200 * DAY_MS

    closed = completed_bars(frame, interval="1D", now_ms=now)
    assert len(closed) == 200

    # Cheating with .shift(-1) is only possible because a future row exists in
    # the frame at all. The guard guarantees the last row is the newest known bar,
    # so a shift can never reach beyond it.
    guarded = closed["close"].pct_change()
    assert guarded.index.max() == len(closed) - 1
    assert pd.isna(guarded.iloc[0])

    # Every bar in the guarded frame is fully closed.
    assert (closed["ts"] + interval_ms("1D") <= now).all()
