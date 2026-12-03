"""Bar intervals supported by the Bitget v3 market-data API.

Verified against the official docs (GET /api/v3/market/candles, 2026-12):
interval must be one of 1m,3m,5m,15m,30m,1H,4H,6H,12H,1D.

Reality (tokenised stock / rtoken) symbols additionally restrict intervals to
1m,5m,15m,1H,4H,1D and only support the `market` candle type.
"""

from __future__ import annotations

INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1H": 3_600_000,
    "4H": 14_400_000,
    "6H": 21_600_000,
    "12H": 43_200_000,
    "1D": 86_400_000,
}

RT_ONLY_INTERVALS: frozenset[str] = frozenset({"1m", "5m", "15m", "1H", "4H", "1D"})


class UnknownIntervalError(ValueError):
    """Raised when an interval is not in the Bitget-supported set."""


def interval_ms(interval: str) -> int:
    """Return the bar length in milliseconds for a Bitget interval label."""
    try:
        return INTERVAL_MS[interval]
    except KeyError:
        raise UnknownIntervalError(
            f"Unsupported interval {interval!r}. Supported: {', '.join(INTERVAL_MS)}"
        ) from None


def canonical_interval(interval: str) -> str:
    """Normalise a user-supplied interval to the exact casing Bitget requires.

    Bitget is case-sensitive: ``4h`` returns HTTP 400 ("Parameter 4h error")
    while ``4H`` works. Minute bars are lowercase and hour/day bars uppercase, so
    a naive call to ``.upper()`` would break the minute intervals. Matching
    case-insensitively against the known set and returning the canonical label
    keeps config files and CLI flags forgiving without guessing.
    """
    lowered = {label.lower(): label for label in INTERVAL_MS}
    try:
        return lowered[interval.strip().lower()]
    except KeyError:
        raise UnknownIntervalError(
            f"Unsupported interval {interval!r}. Supported: {', '.join(INTERVAL_MS)}"
        ) from None


def supports_reality(interval: str) -> bool:
    """Whether a reality/rtoken symbol supports this interval."""
    interval_ms(interval)
    return interval in RT_ONLY_INTERVALS
