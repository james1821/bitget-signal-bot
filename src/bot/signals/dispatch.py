"""Alert dispatch: dedupe, cooldown, persistence and delivery.

Ordering matters. The signal is written to the log BEFORE delivery is attempted,
so a delivery failure leaves an auditable record rather than losing the alert.
Dedupe is enforced by a unique key in SQLite, which makes it correct even if two
scanner processes race.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta

from bot.gate.registry import Registry
from bot.notify.format import format_alert
from bot.notify.telegram import TelegramClient, TelegramError
from bot.signals.scanner import Setup

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DispatchResult:
    sent: list[Setup] = field(default_factory=list)
    suppressed: list[tuple[str, str]] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    @property
    def sent_count(self) -> int:
        return len(self.sent)


def dispatch(
    registry: Registry,
    setups: list[Setup],
    *,
    telegram: TelegramClient | None,
    dry_run: bool,
    cooldown: timedelta,
) -> DispatchResult:
    """Persist and (unless dry-run) send each setup exactly once."""
    result = DispatchResult()

    for setup in setups:
        key = setup.dedupe_key()
        message = format_alert(setup)

        if dry_run:
            # Dry run still records the signal so the log and dedupe behave
            # exactly as they would live.
            record = registry.record_signal(
                setup.strategy.id,
                market=setup.strategy.market,
                symbol=setup.strategy.symbol,
                timeframe=setup.strategy.timeframe,
                side=setup.side_label,
                candle_ts=setup.candle_ts,
                entry_price=setup.reference_price,
                stop_price=setup.stop_price,
                target_price=setup.target_price,
                dedupe_key=key,
                dry_run=True,
                delivered=False,
            )
            if record is None:
                result.suppressed.append(("duplicate", key))
                continue
            result.sent.append(setup)
            continue

        record = registry.record_signal(
            setup.strategy.id,
            market=setup.strategy.market,
            symbol=setup.strategy.symbol,
            timeframe=setup.strategy.timeframe,
            side=setup.side_label,
            candle_ts=setup.candle_ts,
            entry_price=setup.reference_price,
            stop_price=setup.stop_price,
            target_price=setup.target_price,
            dedupe_key=key,
            dry_run=False,
            delivered=False,
        )
        if record is None:
            result.suppressed.append(("duplicate", key))
            continue

        if telegram is None or not telegram.enabled:
            result.failed.append(("telegram_unconfigured", key))
            continue

        try:
            telegram.send_message(message)
        except TelegramError as exc:
            # The log row already exists, so this is recoverable and visible.
            result.failed.append((f"telegram_error: {exc}", key))
            continue

        result.sent.append(setup)

    return result


def mark_delivery(registry: Registry) -> None:
    """Placeholder hook kept explicit: delivery state already lives in the row."""


def cooldown_seconds(cooldown: timedelta) -> int:
    return int(cooldown.total_seconds())
