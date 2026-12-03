"""Interval mapping and Bitget client behaviour, with no real network access."""

from __future__ import annotations

import httpx
import pytest

from bot.data.client import (
    HISTORY_MAX_SPAN_MS,
    BitgetAPIError,
    BitgetClient,
    RateLimiter,
)
from bot.data.intervals import (
    INTERVAL_MS,
    UnknownIntervalError,
    canonical_interval,
    interval_ms,
    supports_reality,
)

# ---------------------------------------------------------------- intervals


def test_documented_intervals_are_all_present() -> None:
    expected = {"1m", "3m", "5m", "15m", "30m", "1H", "4H", "6H", "12H", "1D"}
    assert set(INTERVAL_MS) == expected


@pytest.mark.parametrize(
    ("label", "expected_ms"),
    [("1m", 60_000), ("15m", 900_000), ("1H", 3_600_000), ("4H", 14_400_000), ("1D", 86_400_000)],
)
def test_interval_ms_matches_bitget_labels(label: str, expected_ms: int) -> None:
    assert interval_ms(label) == expected_ms


def test_intervals_are_case_sensitive_as_the_api_requires() -> None:
    """Bitget documents '1H'/'1D' with capitals; '1h' must not silently pass."""
    with pytest.raises(UnknownIntervalError):
        interval_ms("1h")


def test_unknown_interval_lists_valid_options() -> None:
    with pytest.raises(UnknownIntervalError, match="1D"):
        interval_ms("7D")


def test_reality_symbols_have_a_restricted_interval_set() -> None:
    assert supports_reality("1H")
    assert not supports_reality("3m")
    assert not supports_reality("30m")


# --- regression: Bitget is case-sensitive about interval labels -----------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("1d", "1D"),
        ("1D", "1D"),
        ("4h", "4H"),
        ("4H", "4H"),
        ("1h", "1H"),
        ("15m", "15m"),
        ("30m", "30m"),
        ("  12h  ", "12H"),
    ],
)
def test_canonical_interval_fixes_casing(given: str, expected: str) -> None:
    """Live API rejects '4h' with HTTP 400 'Parameter 4h error'.

    Minute labels stay lowercase and hour/day labels uppercase, so this cannot be
    implemented as a blanket .upper().
    """
    assert canonical_interval(given) == expected


def test_canonical_interval_rejects_nonsense() -> None:
    with pytest.raises(UnknownIntervalError):
        canonical_interval("7D")


def test_client_sends_canonical_interval_to_the_api() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.url.params))
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": []})

    with _client(handler) as client:
        client.candles("SPOT", "BTCUSDT", "4h")

    assert captured["interval"] == "4H"


# ------------------------------------------------------------------- client


def _client(handler) -> BitgetClient:
    return BitgetClient(
        max_per_second=10_000,  # no sleeping in tests
        max_retries=1,
        backoff_base=0.0,
        transport=httpx.MockTransport(handler),
    )


def test_successful_payload_data_is_unwrapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": [1, 2, 3]})

    with _client(handler) as client:
        assert client.instruments("SPOT") == [1, 2, 3]


def test_error_code_raises_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "40034", "msg": "bad symbol", "data": []})

    with _client(handler) as client, pytest.raises(BitgetAPIError) as excinfo:
        client.candles("SPOT", "NOPEUSDT", "1D")

    assert excinfo.value.code == "40034"
    assert excinfo.value.msg == "bad symbol"


def test_retryable_status_is_retried_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": [{"a": 1}]})

    with _client(handler) as client:
        assert client.instruments("SPOT") == [{"a": 1}]
    assert calls["n"] == 2


def test_retries_are_bounded() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={})

    with _client(handler) as client, pytest.raises(RuntimeError):
        client.instruments("SPOT")
    assert calls["n"] == 2  # initial attempt + 1 retry


def test_client_error_is_not_retried_and_message_is_surfaced() -> None:
    """A 400 means "your request is wrong"; retrying it hides the real cause.

    Bitget returns JSON in the 400 body, e.g.
    {"code":"40020","msg":"Parameter 4h error"}, so that must reach the caller.
    """
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            400, json={"code": "40020", "msg": "Parameter 4h error", "data": None}
        )

    with _client(handler) as client, pytest.raises(BitgetAPIError) as excinfo:
        client.candles("SPOT", "BTCUSDT", "4h")

    assert calls["n"] == 1, "a 4xx must fail fast, not be retried"
    assert excinfo.value.code == "40020"
    assert "4h" in excinfo.value.msg


def test_server_error_is_retried_not_failed_fast() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={"code": "500", "msg": "boom"})

    with _client(handler) as client, pytest.raises(RuntimeError):
        client.instruments("SPOT")
    assert calls["n"] == 2


def test_non_json_error_body_still_raises_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="<html>not found</html>")

    with _client(handler) as client, pytest.raises(BitgetAPIError) as excinfo:
        client.instruments("SPOT")
    assert excinfo.value.code == "404"


def test_candles_sends_documented_parameters() -> None:
    captured: dict[str, str] = {}
    path: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.url.params))
        path["value"] = request.url.path
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": []})

    with _client(handler) as client:
        client.candles("SPOT", "BTCUSDT", "1D", start_ms=1000, end_ms=2000, limit=5)

    assert captured["category"] == "SPOT"
    assert captured["symbol"] == "BTCUSDT"
    assert captured["interval"] == "1D"
    assert captured["startTime"] == "1000"
    assert captured["endTime"] == "2000"
    assert captured["limit"] == "5"
    assert path["value"] == "/api/v3/market/candles"


def test_candles_limit_is_capped_at_1000() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.url.params))
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": []})

    with _client(handler) as client:
        client.candles("SPOT", "BTCUSDT", "1D", limit=5000)

    assert captured["limit"] == "1000"


def test_history_candles_rejects_span_over_90_days() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": []})

    with (
        _client(handler) as client,
        pytest.raises(ValueError, match="90-day"),
    ):
        client.history_candles("SPOT", "BTCUSDT", "1D", start_ms=0, end_ms=HISTORY_MAX_SPAN_MS + 1)


def test_history_candles_accepts_exactly_90_days() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "00000", "msg": "success", "data": []})

    with _client(handler) as client:
        rows = client.history_candles(
            "SPOT", "BTCUSDT", "1D", start_ms=0, end_ms=HISTORY_MAX_SPAN_MS
        )
    assert rows == []


def test_rate_limiter_enforces_a_minimum_gap() -> None:
    import time

    limiter = RateLimiter(max_per_second=50)  # 20ms floor
    start = time.monotonic()
    for _ in range(4):
        limiter.wait()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.05  # 3 gaps of >=20ms


def test_rate_limiter_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0)
