"""Read-only local dashboard."""

from bot.web.server import serve
from bot.web.state import build_state

__all__ = ["build_state", "serve"]
