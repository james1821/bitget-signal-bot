"""Signal generation, dedupe, the signal log and alert dispatch."""

from bot.signals.dispatch import DispatchResult, cooldown_seconds, dispatch
from bot.signals.scanner import (
    ScanOutcome,
    Setup,
    evaluate_strategy,
    in_cooldown,
    replay,
    scan_once,
)

__all__ = [
    "DispatchResult",
    "ScanOutcome",
    "Setup",
    "cooldown_seconds",
    "dispatch",
    "evaluate_strategy",
    "in_cooldown",
    "replay",
    "scan_once",
]
