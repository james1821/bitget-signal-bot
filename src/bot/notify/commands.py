"""Telegram command handling: /status and /signals.

Commands are handled by polling getUpdates rather than an async library, which
keeps the dependency surface small. The handler is a pure function of the
registry so it can be tested without a network.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from bot.gate.registry import Registry
from bot.notify.format import format_status
from bot.notify.telegram import TelegramClient, TelegramError

logger = logging.getLogger(__name__)


def handle_command(registry: Registry, text: str, *, dry_run: bool) -> str:
    """Return the reply for a single command string."""
    parts = (text or "").strip().split()
    if not parts:
        return _help()
    command = parts[0].split("@")[0].lower()

    if command == "/status":
        return _status(registry, dry_run=dry_run)
    if command == "/signals":
        return _signals(registry)
    if command in {"/help", "/start"}:
        return _help()
    return f"Unknown command {command!r}.\n\n" + _help()


def _status(registry: Registry, *, dry_run: bool) -> str:
    counts = registry.counts_by_status()
    recent = registry.recent_signals(limit=50)
    return format_status(
        live=len(registry.live_strategies()),
        expired=counts.get("expired", 0),
        disabled=counts.get("disabled", 0),
        recent_signals=len(recent),
        dry_run=dry_run,
    )


def _signals(registry: Registry) -> str:
    signals = registry.recent_signals(limit=10)
    if not signals:
        return "No signals logged yet. This is normal: the gate refuses most setups."
    lines = ["Recent signals (newest first):"]
    for signal in signals:
        when = signal.sent_at
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        lines.append(
            f"- {when:%Y-%m-%d %H:%M} {signal.side.upper()} {signal.symbol} "
            f"({signal.timeframe}) entry {signal.entry_price:,.8g} "
            f"stop {signal.stop_price:,.8g} target {signal.target_price:,.8g} "
            f"[{signal.outcome}]"
        )
    lines.append("")
    lines.append("Historical estimates, not guarantees.")
    return "\n".join(lines)


def _help() -> str:
    return (
        "bitget-signal-bot commands:\n"
        "/status  - registry and signal counts\n"
        "/signals - recent alerts with outcomes\n\n"
        "Notify-only: this bot never places orders."
    )


def poll_once(
    registry: Registry,
    telegram: TelegramClient,
    *,
    offset: int | None,
    dry_run: bool,
) -> int | None:
    """Process one batch of updates and return the next offset."""
    try:
        updates = telegram.get_updates(offset=offset)
    except TelegramError as exc:
        logger.warning("getUpdates failed: %s", exc)
        return offset

    next_offset = offset
    for update in updates:
        next_offset = max(next_offset or 0, int(update.get("update_id", 0)) + 1)
        message = update.get("message") or {}
        text = message.get("text") or ""
        chat_id = str((message.get("chat") or {}).get("id", ""))
        if chat_id != str(telegram.chat_id):
            # Ignore other chats outright rather than replying to strangers.
            continue
        reply = handle_command(registry, text, dry_run=dry_run)
        try:
            telegram.send_message(reply)
        except TelegramError as exc:
            logger.warning("failed to reply: %s", exc)
    return next_offset


def now() -> datetime:
    return datetime.now(UTC)
