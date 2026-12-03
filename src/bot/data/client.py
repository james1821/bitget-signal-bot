"""HTTP client for Bitget v3 public market-data endpoints.

Authentication is deliberately absent: these endpoints are public and this project
never holds trading credentials.

Endpoints used (verified against https://www.bitget.com/docs/catalog/market, 2026-12):

    GET /api/v3/market/time                 server time
    GET /api/v3/market/instruments          instrument specs, incl. isReality
    GET /api/v3/market/tickers              latest quotes / turnover
    GET /api/v3/market/candles              1000 bars/page, recent window
    GET /api/v3/market/history-candles      >90d old bars, 100/page, 90d max span
    GET /api/v3/market/history-fund-rate    funding settlements, last 90 days

Documented rate limit for all of the above: 20 requests/second/IP.
"""

from __future__ import annotations

import logging
import random
import time
from types import TracebackType
from typing import Any

import httpx

from bot.data.intervals import canonical_interval

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.bitget.com"
SUCCESS_CODE = "00000"

CANDLES_PAGE_MAX = 1000
HISTORY_PAGE_MAX = 100
HISTORY_MAX_SPAN_MS = 90 * 86_400_000

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def _try_json(response: httpx.Response) -> dict[str, Any] | None:
    """Best-effort JSON decode; Bitget 4xx bodies are JSON despite the status."""
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


class BitgetAPIError(RuntimeError):
    """Bitget returned a non-success business code."""

    def __init__(self, code: str, msg: str, path: str) -> None:
        super().__init__(f"Bitget API error {code} on {path}: {msg}")
        self.code = code
        self.msg = msg
        self.path = path


class RateLimiter:
    """Serialised minimum-interval limiter.

    Bitget allows 20 req/s/IP. We default to a deliberately lower rate so a
    multi-endpoint sweep does not trip the shared IP bucket.
    """

    def __init__(self, max_per_second: float) -> None:
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive")
        self._min_interval = 1.0 / max_per_second
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is None:
            self._last = time.monotonic()
            return
        elapsed = time.monotonic() - self._last
        remaining = self._min_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last = time.monotonic()


class BitgetClient:
    """Thin, retrying, rate-limited wrapper over Bitget public market data."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        max_per_second: float = 8.0,
        timeout: float = 20.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._limiter = RateLimiter(max_per_second)
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"User-Agent": "bitget-signal-bot/0.1 (+research, notify-only)"},
            transport=transport,
        )

    def __enter__(self) -> BitgetClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET with bounded exponential backoff on transient failures.

        A 4xx is never retried: Bitget reports validation failures as HTTP 400
        with a JSON body such as ``{"code": "40020", "msg": "Parameter 4h
        error"}``. Retrying that wastes seconds and hides the real cause, so the
        body is parsed and raised as a BitgetAPIError instead.
        """
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            self._limiter.wait()
            try:
                resp = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    break
                delay = self._backoff_base * (2**attempt) + random.uniform(0, 0.25)
                logger.warning(
                    "transport error (attempt %d/%d) %s: %s; retrying in %.2fs",
                    attempt + 1,
                    self._max_retries + 1,
                    path,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            payload = _try_json(resp)

            if resp.status_code in RETRYABLE_STATUS:
                last_exc = httpx.HTTPStatusError(
                    f"retryable status {resp.status_code}", request=resp.request, response=resp
                )
                if attempt >= self._max_retries:
                    break
                delay = self._backoff_base * (2**attempt) + random.uniform(0, 0.25)
                logger.warning(
                    "retryable status %d (attempt %d/%d) %s; retrying in %.2fs",
                    resp.status_code,
                    attempt + 1,
                    self._max_retries + 1,
                    path,
                    delay,
                )
                time.sleep(delay)
                continue

            if resp.status_code >= 400:
                if payload is not None and "code" in payload:
                    raise BitgetAPIError(
                        str(payload["code"]), str(payload.get("msg", "")), path
                    )
                raise BitgetAPIError(str(resp.status_code), resp.reason_phrase, path)

            if not resp.is_success:
                last_exc = httpx.HTTPStatusError(
                    f"unexpected status {resp.status_code}", request=resp.request, response=resp
                )
                break

            if payload is None:
                raise BitgetAPIError("invalid-json", "response was not valid JSON", path)

            code = str(payload.get("code", ""))
            if code != SUCCESS_CODE:
                raise BitgetAPIError(code, str(payload.get("msg", "")), path)
            return payload.get("data")
        raise RuntimeError(f"GET {path} failed after {self._max_retries + 1} attempts") from last_exc

    # -- metadata -----------------------------------------------------------

    def server_time(self) -> int:
        data = self._get("/api/v3/market/time")
        return int(data["serverTime"])

    def instruments(self, category: str) -> list[dict[str, Any]]:
        data = self._get("/api/v3/market/instruments", {"category": category})
        return list(data or [])

    def tickers(self, category: str) -> list[dict[str, Any]]:
        data = self._get("/api/v3/market/tickers", {"category": category})
        return list(data or [])

    # -- candles ------------------------------------------------------------

    def candles(
        self,
        category: str,
        symbol: str,
        interval: str,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int = CANDLES_PAGE_MAX,
    ) -> list[list[str]]:
        """Recent-window candles. Rows are ascending: [ts,o,h,l,c,baseVol,quoteVol]."""
        params: dict[str, Any] = {
            "category": category,
            "symbol": symbol,
            "interval": canonical_interval(interval),
            "limit": str(min(limit, CANDLES_PAGE_MAX)),
        }
        if start_ms is not None:
            params["startTime"] = str(start_ms)
        if end_ms is not None:
            params["endTime"] = str(end_ms)
        return list(self._get("/api/v3/market/candles", params) or [])

    def history_candles(
        self,
        category: str,
        symbol: str,
        interval: str,
        *,
        start_ms: int,
        end_ms: int,
        limit: int = HISTORY_PAGE_MAX,
    ) -> list[list[str]]:
        """Bars older than ~90 days. Max 90-day query span, max 100 rows/page."""
        span = end_ms - start_ms
        if span > HISTORY_MAX_SPAN_MS:
            raise ValueError(
                f"history-candles span {span}ms exceeds the 90-day API maximum; chunk upstream"
            )
        params = {
            "category": category,
            "symbol": symbol,
            "interval": canonical_interval(interval),
            "startTime": str(start_ms),
            "endTime": str(end_ms),
            "limit": str(min(limit, HISTORY_PAGE_MAX)),
        }
        return list(self._get("/api/v3/market/history-candles", params) or [])

    def funding_rate_history(
        self,
        category: str,
        symbol: str,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Funding settlements. The API only retains the last 90 days."""
        params: dict[str, Any] = {
            "category": category,
            "symbol": symbol,
            "limit": str(limit),
        }
        if cursor is not None:
            params["cursor"] = cursor
        return dict(self._get("/api/v3/market/history-fund-rate", params) or {})
