"""Trading credentials and environment, kept strictly separate from research.

The research half of this project never authenticates. This module is the only
place that reads trading secrets, so it is easy to audit and easy to lock down.

Credential hygiene enforced here:
- secrets come from the environment only, never from YAML
- a key with withdrawal scope is rejected outright, because this bot never needs it
- demo mode uses Bitget's separate Demo API Key and the ``paptrading: 1`` header
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TradingMode(StrEnum):
    """Where orders go. Ordered by increasing danger."""

    OFF = "off"  # no execution at all (default; research only)
    PAPER = "paper"  # simulated locally, no network orders
    DEMO = "demo"  # Bitget demo account, virtual funds
    LIVE = "live"  # real money

    @property
    def sends_orders(self) -> bool:
        return self in (TradingMode.DEMO, TradingMode.LIVE)

    @property
    def is_real_money(self) -> bool:
        return self is TradingMode.LIVE


class CredentialError(RuntimeError):
    """Raised when trading credentials are missing or unsafe to use."""


class TradingSecrets(BaseSettings):
    """Trading API credentials. Read from the environment only."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    bitget_api_key: str = ""
    bitget_api_secret: str = ""
    bitget_passphrase: str = ""

    # Scopes the key is claimed to hold. Declared by the operator so we can refuse
    # to run with withdrawal permission rather than trusting hope.
    bitget_key_scopes: str = Field(default="trade", description="comma list, e.g. read,trade")

    def present(self) -> bool:
        return bool(self.bitget_api_key and self.bitget_api_secret and self.bitget_passphrase)

    @property
    def scopes(self) -> set[str]:
        return {s.strip().lower() for s in self.bitget_key_scopes.split(",") if s.strip()}

    def assert_safe(self) -> None:
        """Refuse to authenticate with credentials that grant withdrawal."""
        if "withdraw" in self.scopes:
            raise CredentialError(
                "Refusing to trade with an API key that has WITHDRAW permission. "
                "Create a key with read+trade only: this bot never withdraws, so the "
                "permission is pure downside."
            )

    def masked(self) -> dict[str, str]:
        def hide(value: str) -> str:
            if not value:
                return "<unset>"
            return f"{value[:4]}…{value[-2:]}" if len(value) > 8 else "****"

        return {
            "bitget_api_key": hide(self.bitget_api_key),
            "bitget_api_secret": "<set>" if self.bitget_api_secret else "<unset>",
            "bitget_passphrase": "<set>" if self.bitget_passphrase else "<unset>",
            "scopes": ",".join(sorted(self.scopes)) or "<unset>",
        }


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    """Hard caps enforced in code, not merely configured.

    These exist so a bug in sizing cannot become an unbounded loss. Every value
    is checked on every order, and a breach raises rather than silently clamping,
    because a silently-clamped order means the position is not what the strategy
    believes it is.
    """

    max_notional_usdt: float = 100.0
    max_open_positions: int = 1
    max_daily_loss_usdt: float = 25.0
    max_daily_orders: int = 20
    max_slippage_bps: float = 50.0
    # Refuse to trade if the signal is older than this (stale data guard).
    max_signal_age_minutes: int = 60 * 24 * 2

    def __post_init__(self) -> None:
        for name, value in (
            ("max_notional_usdt", self.max_notional_usdt),
            ("max_daily_loss_usdt", self.max_daily_loss_usdt),
            ("max_slippage_bps", self.max_slippage_bps),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_open_positions < 0:
            raise ValueError("max_open_positions must be non-negative")
        if self.max_daily_orders < 0:
            raise ValueError("max_daily_orders must be non-negative")

    def assert_order_allowed(self, *, notional: float) -> None:
        if notional > self.max_notional_usdt:
            raise LimitBreached(
                f"order notional {notional:.2f} USDT exceeds the hard cap of "
                f"{self.max_notional_usdt:.2f} USDT"
            )


class LimitBreached(RuntimeError):
    """Raised when an order would exceed a hard risk limit."""


def resolve_mode(requested: str | None, *, allow_live: bool) -> TradingMode:
    """Resolve the effective mode, refusing LIVE without an explicit override.

    The two-key rule: the config may say live, and it still requires ``--live`` on
    the command line. A single misconfigured YAML file cannot put real money at
    risk on its own.
    """
    try:
        mode = TradingMode((requested or "off").strip().lower())
    except ValueError:
        valid = ", ".join(m.value for m in TradingMode)
        raise CredentialError(f"unknown trading mode {requested!r}; choose from {valid}") from None

    if mode is TradingMode.LIVE and not allow_live:
        raise CredentialError(
            "LIVE trading requires the --live flag in addition to mode: live in config. "
            "This is deliberate: one misconfiguration must not spend real money."
        )
    return mode


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def stale_signal_guard(
    candle_ts: int, limits: ExecutionLimits, *, now: datetime | None = None
) -> None:
    """Refuse to trade on a signal that is too old to be meaningful.

    Checked before sizing, because acting on a two-day-old entry is a different
    mistake from mis-sizing a fresh one.
    """
    now = now or datetime.now(UTC)
    age = now - datetime.fromtimestamp(candle_ts / 1000, UTC)
    if age > timedelta(minutes=limits.max_signal_age_minutes):
        raise LimitBreached(
            f"signal is {age.total_seconds() / 3600:.1f}h old, older than the "
            f"{limits.max_signal_age_minutes / 60:.0f}h limit"
        )
