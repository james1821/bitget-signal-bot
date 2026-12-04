"""Broker abstraction: paper, demo and live, behind one interface.

The point of this layer is that the *same* executor code runs in every mode, so
switching from paper to live does not switch to a different code path that has
never been exercised. Only the transport changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from bot.execution.safety import ExecutionLimits, LimitBreached

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OrderRequest:
    symbol: str
    side: str  # buy / sell
    size: float
    order_type: str = "market"
    price: float | None = None
    client_oid: str | None = None
    notional_usdt: float | None = None

    def validate(self) -> None:
        if self.side not in {"buy", "sell"}:
            raise ValueError(f"invalid side {self.side!r}")
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.order_type == "limit" and not self.price:
            raise ValueError("limit orders require a price")
        if self.client_oid and len(self.client_oid) > 40:
            raise ValueError("clientOid must be <= 40 characters (Bitget limit)")


@dataclass(slots=True)
class OrderResult:
    ok: bool
    mode: str
    symbol: str
    side: str
    size: float
    client_oid: str
    order_id: str = ""
    price: float | None = None
    error: str = ""
    simulated: bool = False

    def as_row(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "symbol": self.symbol,
            "side": self.side,
            "size": self.size,
            "client_oid": self.client_oid,
            "order_id": self.order_id,
            "price": self.price,
            "error": self.error,
            "simulated": self.simulated,
        }


class Broker(Protocol):
    mode: str

    def place(self, request: OrderRequest) -> OrderResult: ...

    def cancel(self, *, symbol: str, client_oid: str) -> OrderResult: ...

    def open_positions(self) -> int: ...


@dataclass(slots=True)
class PaperBroker:
    """Fully local simulation. Sends nothing over the network.

    Fills at the requested price (or the caller's reference price for market
    orders), which is optimistic. That is deliberate and stated: paper mode
    verifies plumbing, it does not estimate slippage. Cost realism lives in the
    backtester, which already models fees and slippage.
    """

    starting_cash: float = 1000.0
    cash: float = field(init=False)
    fills: list[OrderResult] = field(default_factory=list)
    mode: str = "paper"

    def __post_init__(self) -> None:
        self.cash = self.starting_cash

    def place(self, request: OrderRequest) -> OrderResult:
        request.validate()
        price = request.price or 0.0
        cost = price * request.size if price else 0.0
        if request.side == "buy" and cost > self.cash:
            return OrderResult(
                ok=False,
                mode=self.mode,
                symbol=request.symbol,
                side=request.side,
                size=request.size,
                client_oid=request.client_oid or "",
                error="insufficient paper cash",
                simulated=True,
            )
        if request.side == "buy":
            self.cash -= cost
        else:
            self.cash += cost

        result = OrderResult(
            ok=True,
            mode=self.mode,
            symbol=request.symbol,
            side=request.side,
            size=request.size,
            client_oid=request.client_oid or "",
            order_id=f"paper-{len(self.fills) + 1}",
            price=price or None,
            simulated=True,
        )
        self.fills.append(result)
        return result

    def cancel(self, *, symbol: str, client_oid: str) -> OrderResult:
        return OrderResult(
            ok=True,
            mode=self.mode,
            symbol=symbol,
            side="",
            size=0.0,
            client_oid=client_oid,
            simulated=True,
        )

    def open_positions(self) -> int:
        # Paper mode tracks no position state; the executor's own ledger decides.
        return 0


class ExchangeBroker:
    """Wraps the signed client. Used for both demo and live."""

    def __init__(self, client, *, mode: str) -> None:
        self._client = client
        self.mode = mode

    def place(self, request: OrderRequest) -> OrderResult:
        request.validate()
        try:
            data = self._client.place_spot_order(
                symbol=request.symbol,
                side=request.side,
                size=f"{request.size:.8f}".rstrip("0").rstrip("."),
                order_type=request.order_type,
                price=f"{request.price:.8f}".rstrip("0").rstrip(".") if request.price else None,
                client_oid=request.client_oid,
            )
        except Exception as exc:
            logger.warning("order failed on %s: %s", request.symbol, exc)
            return OrderResult(
                ok=False,
                mode=self.mode,
                symbol=request.symbol,
                side=request.side,
                size=request.size,
                client_oid=request.client_oid or "",
                error=str(exc),
            )
        return OrderResult(
            ok=True,
            mode=self.mode,
            symbol=request.symbol,
            side=request.side,
            size=request.size,
            client_oid=request.client_oid or "",
            order_id=str((data or {}).get("orderId", "")),
            price=request.price,
        )

    def cancel(self, *, symbol: str, client_oid: str) -> OrderResult:
        try:
            data = self._client.cancel_spot_order(symbol=symbol, client_oid=client_oid)
        except Exception as exc:
            return OrderResult(
                ok=False,
                mode=self.mode,
                symbol=symbol,
                side="",
                size=0.0,
                client_oid=client_oid,
                error=str(exc),
            )
        return OrderResult(
            ok=True,
            mode=self.mode,
            symbol=symbol,
            side="",
            size=0.0,
            client_oid=client_oid,
            order_id=str((data or {}).get("orderId", "")),
        )

    def open_positions(self) -> int:
        try:
            return len(self._client.open_orders())
        except Exception:
            return 0


@dataclass(slots=True)
class RiskGuard:
    """Enforces the hard limits before any order reaches a broker.

    State is kept in memory for the session. On restart the counters reset, which
    is why ``max_notional_usdt`` is the real backstop: it bounds a single order
    regardless of how many times the process restarts.
    """

    limits: ExecutionLimits
    day: str = field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d"))
    orders_today: int = 0
    realised_pnl_today: float = 0.0
    open_positions: int = 0

    def _roll_day(self) -> None:
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        if today != self.day:
            self.day = today
            self.orders_today = 0
            self.realised_pnl_today = 0.0

    def check(self, request: OrderRequest) -> None:
        """Raise LimitBreached if this order must not be sent."""
        self._roll_day()
        self.limits.assert_order_allowed(notional=request.notional_usdt or 0.0)

        if self.orders_today >= self.limits.max_daily_orders:
            raise LimitBreached(f"daily order cap reached ({self.limits.max_daily_orders})")
        if self.open_positions >= self.limits.max_open_positions:
            raise LimitBreached(f"open position cap reached ({self.limits.max_open_positions})")
        if self.realised_pnl_today <= -abs(self.limits.max_daily_loss_usdt):
            raise LimitBreached(
                f"daily loss limit reached ({self.realised_pnl_today:.2f} USDT "
                f"against a {self.limits.max_daily_loss_usdt:.2f} cap)"
            )

    def record_order(self) -> None:
        self._roll_day()
        self.orders_today += 1

    def record_realised(self, pnl: float) -> None:
        self._roll_day()
        self.realised_pnl_today += pnl

    def is_halted(self) -> bool:
        self._roll_day()
        return self.realised_pnl_today <= -abs(self.limits.max_daily_loss_usdt)


class KillSwitch:
    """Process-wide stop. Set by a file so an operator can trip it externally.

    A file is used rather than an in-memory flag because the thing you reach for
    when something is going wrong is a shell, not a Python console.
    """

    def __init__(self, path) -> None:
        from pathlib import Path

        self.path = Path(path)

    def engage(self, reason: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).isoformat()
        self.path.write_text(f"{stamp} {reason}".strip(), encoding="utf-8")

    def release(self) -> None:
        self.path.unlink(missing_ok=True)

    def engaged(self) -> bool:
        return self.path.exists()

    def reason(self) -> str:
        if not self.engaged():
            return ""
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except OSError:
            return "kill switch engaged"

    def assert_clear(self) -> None:
        if self.engaged():
            raise LimitBreached(f"kill switch is engaged: {self.reason()}")
