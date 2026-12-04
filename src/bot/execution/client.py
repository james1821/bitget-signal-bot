"""Signed Bitget trading client.

Signature scheme, per the official docs:

    prehash = timestamp + METHOD + requestPath + "?" + queryString + body
    signature = base64(hmac_sha256(secret, prehash))

Headers: ACCESS-KEY, ACCESS-SIGN, ACCESS-TIMESTAMP (ms), ACCESS-PASSPHRASE.
Demo trading uses a *Demo* API key and adds ``paptrading: 1``.

Two deliberate choices:
- The signed string is built from the EXACT query string sent, not re-encoded
  from a dict. Re-serialising can reorder or re-quote and produce a signature the
  server rejects, which then looks like a credential problem.
- Timestamps come from the server time endpoint on first use, so clock drift
  cannot silently invalidate every request (Bitget allows only 30s).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from types import TracebackType
from typing import Any
from urllib.parse import urlencode

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.bitget.com"
SUCCESS_CODE = "00000"
MAX_CLOCK_SKEW_MS = 30_000


class BitgetAuthError(RuntimeError):
    """Authentication or permission failure. Never retried."""


class BitgetOrderError(RuntimeError):
    """Order rejected by the exchange."""

    def __init__(self, code: str, msg: str, path: str) -> None:
        super().__init__(f"order rejected ({code}) on {path}: {msg}")
        self.code = code
        self.msg = msg
        self.path = path


def sign(
    *, timestamp: str, method: str, request_path: str, query_string: str, body: str, secret: str
) -> str:
    """Build ACCESS-SIGN exactly as documented."""
    prehash = f"{timestamp}{method.upper()}{request_path}"
    if query_string:
        prehash += f"?{query_string}"
    prehash += body or ""
    digest = hmac.new(secret.encode(), prehash.encode(), digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode()


class BitgetTradeClient:
    """Minimal, signed client for spot order placement and reconciliation."""

    def __init__(
        self,
        *,
        api_key: str,
        api_secret: str,
        passphrase: str,
        demo: bool = True,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not (api_key and api_secret and passphrase):
            raise BitgetAuthError("trading credentials are incomplete")
        self._key = api_key
        self._secret = api_secret
        self._passphrase = passphrase
        self.demo = demo
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)
        self._clock_offset_ms = 0
        self._synced = False

    # ---------------------------------------------------------------- lifecycle

    def __enter__(self) -> BitgetTradeClient:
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

    # ------------------------------------------------------------------- clock

    def sync_clock(self) -> int:
        """Align to server time once, so a skewed local clock cannot break signing."""
        try:
            response = self._client.get("/api/v3/market/time")
            server_ms = int(response.json()["data"]["serverTime"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            logger.warning("could not sync clock with server: %s", exc)
            self._synced = True
            return 0
        local_ms = int(time.time() * 1000)
        self._clock_offset_ms = server_ms - local_ms
        self._synced = True
        if abs(self._clock_offset_ms) > MAX_CLOCK_SKEW_MS:
            logger.warning(
                "local clock is %dms off server time (Bitget rejects >%dms)",
                self._clock_offset_ms,
                MAX_CLOCK_SKEW_MS,
            )
        return self._clock_offset_ms

    def _now_ms(self) -> str:
        if not self._synced:
            self.sync_clock()
        return str(int(time.time() * 1000) + self._clock_offset_ms)

    # ----------------------------------------------------------------- request

    def _headers(self, timestamp: str, signature: str) -> dict[str, str]:
        headers = {
            "ACCESS-KEY": self._key,
            "ACCESS-SIGN": signature,
            "ACCESS-TIMESTAMP": timestamp,
            "ACCESS-PASSPHRASE": self._passphrase,
            "Content-Type": "application/json",
            "locale": "en-US",
        }
        if self.demo:
            # Bitget routes a Demo API key to the paper environment via this header.
            headers["paptrading"] = "1"
        return headers

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        """Signed request. GET builds a query string; POST sends compact JSON."""
        query_string = urlencode(sorted((params or {}).items())) if params else ""
        body_text = json.dumps(body, separators=(",", ":")) if body else ""
        timestamp = self._now_ms()
        signature = sign(
            timestamp=timestamp,
            method=method,
            request_path=path,
            query_string=query_string,
            body=body_text,
            secret=self._secret,
        )

        url = f"{path}?{query_string}" if query_string else path
        response = self._client.request(
            method,
            url,
            headers=self._headers(timestamp, signature),
            content=body_text or None,
        )

        if response.status_code in (401, 403):
            # Never retried, and the body is surfaced: this is a permission problem.
            raise BitgetAuthError(
                f"authentication failed (HTTP {response.status_code}) on {path}: "
                f"{response.text[:300]}"
            )
        try:
            payload = response.json()
        except ValueError:
            raise BitgetOrderError(str(response.status_code), response.text[:300], path) from None

        code = str(payload.get("code", ""))
        if code != SUCCESS_CODE:
            raise BitgetOrderError(code, str(payload.get("msg", "")), path)
        return payload.get("data")

    # ------------------------------------------------------------------ orders

    def place_spot_order(
        self,
        *,
        symbol: str,
        side: str,
        size: str,
        order_type: str = "market",
        price: str | None = None,
        client_oid: str | None = None,
        force: str = "gtc",
    ) -> dict[str, Any]:
        """Place a spot order. ``client_oid`` makes retries idempotent."""
        if side not in {"buy", "sell"}:
            raise ValueError(f"side must be buy/sell, got {side!r}")
        if order_type not in {"market", "limit"}:
            raise ValueError(f"order_type must be market/limit, got {order_type!r}")
        if order_type == "limit" and not price:
            raise ValueError("limit orders require a price")

        body: dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "size": str(size),
        }
        if order_type == "limit":
            body["price"] = str(price)
            body["force"] = force
        if client_oid:
            body["clientOid"] = client_oid

        return self.request("POST", "/api/v2/spot/trade/place-order", body=body) or {}

    def cancel_spot_order(
        self, *, symbol: str, order_id: str | None = None, client_oid: str | None = None
    ) -> dict[str, Any]:
        if not order_id and not client_oid:
            raise ValueError("either order_id or client_oid is required")
        body: dict[str, Any] = {"symbol": symbol}
        if order_id:
            body["orderId"] = order_id
        if client_oid:
            body["clientOid"] = client_oid
        return self.request("POST", "/api/v2/spot/trade/cancel-order", body=body) or {}

    def get_order(self, *, symbol: str, order_id: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        return self.request("GET", "/api/v2/spot/trade/orderInfo", params=params) or {}

    def account_assets(self) -> list[dict[str, Any]]:
        data = self.request("GET", "/api/v2/spot/account/assets")
        return list(data or [])

    def verify_connection(self) -> dict[str, Any]:
        """Prove the credentials work using READ-ONLY calls only.

        Deliberately does not place, amend or cancel anything: connecting an
        account must never be able to change it. A balance read is sufficient
        proof that the key, secret and passphrase all sign correctly, because any
        one of them being wrong produces a 401.

        Returns a structured summary so the CLI can report *what* was found
        without printing raw balances into a log.
        """
        offset = self.sync_clock()
        assets = self.account_assets()

        usable: list[dict[str, Any]] = []
        for asset in assets:
            try:
                available = float(asset.get("available") or 0)
            except (TypeError, ValueError):
                continue
            if available > 0:
                usable.append(
                    {
                        "coin": str(asset.get("coin", "")),
                        "available": available,
                        "frozen": float(asset.get("frozen") or 0),
                    }
                )

        usable.sort(key=lambda a: a["available"], reverse=True)
        return {
            "ok": True,
            "demo": self.demo,
            "clock_offset_ms": offset,
            "assets_total": len(assets),
            "assets_with_balance": usable,
        }

    def open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params = {"symbol": symbol} if symbol else None
        data = self.request("GET", "/api/v2/spot/trade/unfilled-orders", params=params)
        return list(data or [])
