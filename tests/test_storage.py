"""Normalisation, storage round-trip and merge semantics."""

from __future__ import annotations

import pandas as pd

from bot.data.storage import bars_to_frame, merge_frames, read_frame, store_path, write_frame


def test_empty_rows_give_typed_empty_frame() -> None:
    frame = bars_to_frame([])
    assert frame.empty
    assert frame["ts"].dtype == "int64"
    assert frame["close"].dtype == "float64"


def test_rows_become_typed_sorted_frame() -> None:
    rows = [
        ["3000", "3", "4", "2", "3.5", "10", "35"],
        ["1000", "1", "2", "0.5", "1.5", "11", "16"],
        ["2000", "2", "3", "1", "2.5", "12", "30"],
    ]
    frame = bars_to_frame(rows)
    assert list(frame["ts"]) == [1000, 2000, 3000]
    assert frame["close"].dtype == "float64"


def test_duplicate_timestamps_keep_the_last_row() -> None:
    rows = [
        ["1000", "1", "2", "0.5", "1.5", "10", "15"],
        ["1000", "9", "9", "9", "9.0", "99", "99"],
    ]
    frame = bars_to_frame(rows)
    assert len(frame) == 1
    assert frame["close"].iloc[0] == 9.0


def test_extra_columns_beyond_seventh_are_ignored() -> None:
    """Older responses carry an 8th column; it must not break parsing."""
    rows = [["1000", "1", "2", "0.5", "1.5", "10", "15", "999", "extra"]]
    frame = bars_to_frame(rows)
    assert list(frame.columns) == ["ts", "open", "high", "low", "close", "volume", "turnover"]


def test_bars_with_nan_prices_are_dropped() -> None:
    rows = [
        ["1000", "1", "2", "0.5", "1.5", "10", "15"],
        ["2000", "not-a-number", "2", "0.5", "1.5", "10", "15"],
    ]
    assert len(bars_to_frame(rows)) == 1


def test_parquet_round_trip(tmp_path) -> None:
    path = store_path(tmp_path, "SPOT", "BTCUSDT", "1D")
    original = bars_to_frame([["1000", "1", "2", "0.5", "1.5", "10", "15"]])
    write_frame(path, original)

    assert path.exists()
    assert path.name == "1D.parquet"
    loaded = read_frame(path)
    assert loaded is not None
    assert loaded.equals(original)


def test_read_missing_file_returns_none(tmp_path) -> None:
    assert read_frame(store_path(tmp_path, "SPOT", "NOPE", "1D")) is None


def test_merge_is_a_union_that_prefers_the_new_value() -> None:
    existing = bars_to_frame(
        [
            ["1000", "1", "2", "0.5", "1.5", "10", "15"],
            ["2000", "2", "3", "1", "2.5", "10", "25"],
        ]
    )
    incoming = bars_to_frame(
        [
            # corrects the previously partial 2000 bar
            ["2000", "2", "9", "1", "8.5", "50", "425"],
            ["3000", "8.5", "9", "8", "8.7", "10", "87"],
        ]
    )
    merged = merge_frames(existing, incoming)
    assert list(merged["ts"]) == [1000, 2000, 3000]
    assert merged.loc[merged["ts"] == 2000, "close"].iloc[0] == 8.5


def test_merge_with_none_existing_returns_incoming() -> None:
    incoming = bars_to_frame([["1000", "1", "2", "0.5", "1.5", "10", "15"]])
    assert merge_frames(None, incoming).equals(incoming)


def test_merge_with_empty_incoming_returns_existing() -> None:
    existing = bars_to_frame([["1000", "1", "2", "0.5", "1.5", "10", "15"]])
    assert merge_frames(existing, pd.DataFrame()).equals(existing)
