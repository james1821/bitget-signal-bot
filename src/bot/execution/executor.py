"""Executor: turns a gated Setup into an order, through every safety check.

The order of checks is deliberate — cheapest and most fundamental first, so a
hopeless order is rejected before it touches anything stateful:

    kill switch → mode → credentials → staleness → sizing → risk limits → broker

Nothing here decides *whether* a setup is good; the gate already did that. This
module only decides whether an already-approved setup can be executed safely.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from bot.execution.brokers import (
    Broker,
    ExchangeBroker,
    KillSwitch,
    OrderRequest,
    OrderResult,
    PaperBroker,
    RiskGuard,
)
from bot.execution.safety import (
    CredentialError,
    ExecutionLimits,
    LimitBreached,
    TradingMode,
    TradingSecrets,
    stale_signal_guard,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ExecutionDecision:
    executed: bool
    reason: str
    result: OrderResult | None = None
    size: float = 0.0
    notional: float = 0.0

    def as_row(self) -> dict[str, Any]:
        return {
            "executed": self.executed,
            "reason": self.reason,
            "size": self.size,
            "notional": self.notional,
            "order_id": self.result.order_id if self.result else "",
            "mode": self.result.mode if self.result else "",
            "error": self.result.error if self.result else "",
        }


@dataclass(slots=True)
class Executor:
    """Wraps a broker with every guard in front of it."""

    mode: TradingMode
    broker: Broker
    guard: RiskGuard
    kill_switch: KillSwitch
    secrets: TradingSecrets | None = None

    @property
    def limits(self) -> ExecutionLimits:
        return self.guard.limits

    def _check_credentials(self) -> None:
        if not self.mode.sends_orders:
            return
        if self.secrets is None or not self.secrets.present():
            raise CredentialError(
                f"{self.mode.value} mode requires BITGET_API_KEY, BITGET_API_SECRET and "
                f"BITGET_PASSPHRASE in .env"
            )
        self.secrets.assert_safe()

    def size_for(
        self, *, reference_price: float, stop_price: float, equity_usdt: float, risk_pct: float
    ) -> float:
        """Position size from fixed-fractional risk, then capped by notional.

        Sizing off the stop distance (not a fixed notional) is what makes the
        R-based backtest and the live orders refer to the same thing: risking
        ``risk_pct`` of equity per 1R.
        """
        risk_per_unit = abs(reference_price - stop_price)
        if risk_per_unit <= 0 or reference_price <= 0:
            return 0.0
        risk_budget = equity_usdt * risk_pct
        raw = risk_budget / risk_per_unit
        # Never let a tight stop imply a notional larger than the hard cap.
        cap = self.limits.max_notional_usdt / reference_price
        return max(0.0, min(raw, cap))

    def execute(
        self,
        *,
        symbol: str,
        side: int,
        reference_price: float,
        stop_price: float,
        candle_ts: int,
        equity_usdt: float,
        risk_pct: float = 0.01,
        client_oid: str | None = None,
        now: datetime | None = None,
    ) -> ExecutionDecision:
        """Attempt to execute one approved setup."""
        # 1. Kill switch first: it must stop everything even in OFF mode.
        try:
            self.kill_switch.assert_clear()
        except LimitBreached as exc:
            return ExecutionDecision(False, str(exc))

        # 2. Mode.
        if self.mode is TradingMode.OFF:
            return ExecutionDecision(False, "execution is off (research only)")

        # 3. Credentials, before doing arithmetic on money.
        try:
            self._check_credentials()
        except CredentialError as exc:
            return ExecutionDecision(False, str(exc))

        # 4. Data freshness.
        try:
            stale_signal_guard(candle_ts, self.limits, now=now)
        except LimitBreached as exc:
            return ExecutionDecision(False, str(exc))

        # 5. Size.
        size = self.size_for(
            reference_price=reference_price,
            stop_price=stop_price,
            equity_usdt=equity_usdt,
            risk_pct=risk_pct,
        )
        if size <= 0:
            return ExecutionDecision(False, "computed position size is zero")
        notional = size * reference_price

        order_side = "buy" if side > 0 else "sell"
        request = OrderRequest(
            symbol=symbol,
            side=order_side,
            size=size,
            order_type="market",
            client_oid=client_oid,
            notional_usdt=notional,
        )

        # 6. Risk limits.
        try:
            self.guard.check(request)
        except LimitBreached as exc:
            return ExecutionDecision(False, str(exc), size=size, notional=notional)

        # 7. Broker.
        result = self.broker.place(request)
        if result.ok:
            self.guard.record_order()
            logger.info(
                "executed %s %s size=%.8f notional=%.2f mode=%s",
                order_side,
                symbol,
                size,
                notional,
                self.mode.value,
            )
            return ExecutionDecision(True, "executed", result=result, size=size, notional=notional)
        return ExecutionDecision(
            False, f"broker rejected: {result.error}", result=result, size=size, notional=notional
        )


def build_executor(
    *,
    mode: TradingMode,
    limits: ExecutionLimits | None = None,
    secrets: TradingSecrets | None = None,
    kill_switch_path="data/KILL_SWITCH",
    starting_cash: float = 1000.0,
    transport=None,
) -> Executor:
    """Construct the executor for a mode, wiring the right broker.

    DEMO and LIVE use the signed client; DEMO additionally sends ``paptrading: 1``.
    PAPER never touches the network.
    """
    limits = limits or ExecutionLimits()
    guard = RiskGuard(limits=limits)
    kill_switch = KillSwitch(kill_switch_path)

    if mode is TradingMode.PAPER:
        broker: Broker = PaperBroker(starting_cash=starting_cash)
    elif mode in (TradingMode.DEMO, TradingMode.LIVE):
        if secrets is None or not secrets.present():
            raise CredentialError(f"{mode.value} mode requires API credentials in .env")
        secrets.assert_safe()
        from bot.execution.client import BitgetTradeClient

        client = BitgetTradeClient(
            api_key=secrets.bitget_api_key,
            api_secret=secrets.bitget_api_secret,
            passphrase=secrets.bitget_passphrase,
            demo=mode is TradingMode.DEMO,
            transport=transport,
        )
        broker = ExchangeBroker(client, mode=mode.value)
    else:
        # OFF still gets a broker so the object is total, but execute() returns
        # before it is ever used.
        broker = PaperBroker(starting_cash=starting_cash)

    return Executor(mode=mode, broker=broker, guard=guard, kill_switch=kill_switch, secrets=secrets)
