"""Telegram delivery over the plain HTTP API.

Deliberately not python-telegram-bot: the project only needs sendMessage, so a
small httpx call keeps the dependency surface minimal and the failure modes
obvious. Polling for /status and /signals is implemented in the bot module.

No trading credentials are used anywhere in this package. The only secret is a
Telegram bot token, which lives in .env and is never logged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

API_ROOT = "https://api.telegram.org"


class TelegramError(RuntimeError):
    pass


@dataclass(slots=True)
class TelegramClient:
    token: str
    chat_id: str
    timeout: float = 15.0

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def _url(self, method: str) -> str:
        return f"{API_ROOT}/bot{self.token}/{method}"

    def send_message(self, text: str) -> bool:
        """Send one message. Returns False when disabled; raises on API failure.

        Message length is capped at Telegram's 4096-character limit to avoid a
        silent 400 that would otherwise lose an alert.
        """
        if not self.enabled:
            return False
        payload = {
            "chat_id": self.chat_id,
            "text": text[:4096],
            "disable_web_page_preview": True,
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._url("sendMessage"), json=payload)
        if response.status_code >= 400:
            # Never include the token-bearing URL in the log.
            raise TelegramError(
                f"sendMessage failed: HTTP {response.status_code} {response.text[:200]}"
            )
        body = response.json()
        if not body.get("ok", False):
            raise TelegramError(f"sendMessage rejected: {body.get('description', 'unknown')}")
        return True

    def get_updates(self, offset: int | None = None, timeout: int = 0) -> list[dict]:
        """Long-poll for commands. Returns the raw update list."""
        if not self.enabled:
            return []
        params: dict[str, str] = {"timeout": str(timeout)}
        if offset is not None:
            params["offset"] = str(offset)
        with httpx.Client(timeout=self.timeout + timeout) as client:
            response = client.get(self._url("getUpdates"), params=params)
        if response.status_code >= 400:
            raise TelegramError(f"getUpdates failed: HTTP {response.status_code}")
        body = response.json()
        if not body.get("ok", False):
            raise TelegramError(f"getUpdates rejected: {body.get('description')}")
        return list(body.get("result", []))

    def mask(self) -> str:
        return f"chat_id=***{self.chat_id[-3:]}" if self.chat_id else "chat_id=<unset>"
