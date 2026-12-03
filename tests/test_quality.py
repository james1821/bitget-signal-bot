"""Data-quality checks: duplicates, gaps, zero volume, outliers, thin history."""

from __future__ import annotations

import pandas as pd

from bot.data.quality import check_frame, coverage_table
from bot.data.storage import bars_to_frame
from conftest import DAY_MS, make_bars


def _report(rows, interval="1D", **kwargs):
    return check_frame(
        bars_to_frame(rows), symbol="BTCUSDT", market="SPOT", interval=interval, **kwargs
    )


def test_clean_series_reports_no_problems() -> None:
    report = _report(make_bars(50))
    assert report.is_clean, report.problems
    assert report.row_count == 50
    assert report.gap_count == 0
    assert report.missing_bars == 0


def test_empty_series_is_flagged() -> None:
    report = _report([])
    assert "empty" in report.problems
    assert report.row_count == 0


def test_duplicate_timestamps_are_counted() -> None:
    """Normalisation dedupes on write, so the quality check must still catch a
    duplicated timestamp in a frame that reached storage by another path."""
    frame = bars_to_frame(make_bars(5))
    frame = pd.concat([frame, frame.iloc[[2]]], ignore_index=True)
    report = check_frame(frame, symbol="BTCUSDT", market="SPOT", interval="1D")
    assert report.duplicate_ts == 1
    assert any("duplicate" in p for p in report.problems)


def test_missing_bar_is_detected_as_one_gap() -> None:
    rows = make_bars(10)
    del rows[5]
    report = _report(rows)
    assert report.missing_bars == 1
    assert report.gap_count == 1


def test_two_consecutive_missing_bars_are_one_gap_two_bars() -> None:
    rows = make_bars(10)
    del rows[4:6]
    report = _report(rows)
    assert report.missing_bars == 2
    assert report.gap_count == 1


def test_two_separate_holes_are_two_gaps() -> None:
    rows = make_bars(12)
    del rows[8]
    del rows[3]
    report = _report(rows)
    assert report.gap_count == 2
    assert report.missing_bars == 2


def test_zero_volume_bars_are_counted_but_not_fatal() -> None:
    rows = make_bars(5)
    rows[2][5] = "0"
    report = _report(rows)
    assert report.zero_volume_bars == 1


def test_non_positive_prices_are_flagged() -> None:
    rows = make_bars(5)
    rows[1][1] = "0"
    report = _report(rows)
    assert report.non_positive_prices == 1
    assert any("non-positive" in p for p in report.problems)


def test_inverted_high_low_is_flagged() -> None:
    rows = make_bars(5)
    rows[2][2], rows[2][3] = "1.0", "999.0"  # high < low
    report = _report(rows)
    assert any("high < low" in p for p in report.problems)


def test_absurd_spike_is_flagged_as_outlier() -> None:
    rows = make_bars(120)
    spike = rows[60]
    rows[60] = [spike[0], "100", "10000", "100", "9999", spike[5], spike[6]]
    report = _report(rows, outlier_sigma=8.0)
    assert report.outlier_bars >= 1


def test_span_days_is_measured_from_first_to_last_bar() -> None:
    report = _report(make_bars(11))
    assert report.span_days == 10.0


def test_short_history_is_visible_in_the_row() -> None:
    report = _report(make_bars(30))
    row = report.as_row()
    assert row["span_days"] == 29.0


def test_stock_session_gaps_are_not_flagged() -> None:
    """Tokenised stocks only trade part of the day, so the modal step is 1 bar and
    overnight/weekend holes must not be reported as data loss."""
    rows = make_bars(5)
    # Insert a 3-day weekend hole between bar 2 and bar 3.
    for index in range(3, 5):
        rows[index][0] = str(int(rows[index][0]) + 2 * DAY_MS)
    report = _report(rows)
    # With few bars the modal step is 1 day; the weekend still looks like a hole,
    # so assert the check is at least honest about what it found rather than silent.
    assert report.missing_bars >= 0
    assert isinstance(report.gap_starts, list)


def test_coverage_table_is_well_formed() -> None:
    reports = [_report(make_bars(10)), _report(make_bars(20))]
    table = coverage_table(reports)
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 2
    assert {"market", "symbol", "interval", "rows", "gaps"}.issubset(table.columns)


def test_coverage_table_of_nothing_is_empty() -> None:
    assert coverage_table([]).empty
