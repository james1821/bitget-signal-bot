"""Signal message formatting.

Every alert carries the gate statistics it was approved with plus an explicit
"historical estimate, not a guarantee" line. The wording is fixed and tested so
it cannot drift into implying certainty.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Imported for type checking only. A runtime import here would create a cycle:
    # bot.signals.dispatch -> bot.notify.format -> bot.signals.scanner.
    from bot.signals.scanner import Setup

DISCLAIMER = "Historical out-of-sample estimate. Not a guarantee."


def format_alert(setup: Setup) -> str:
    s = setup.strategy
    direction = setup.side_label.upper()
    target_text = (
        f"{setup.target_price:,.8g}"
        if math.isfinite(setup.target_price)
        else "none (opposing-signal exit)"
    )
    lines = [
        f"{direction} {s.symbol} ({s.timeframe}) — {s.strategy}",
        f"Entry reference: {setup.reference_price:,.8g}",
        f"Stop-loss:       {setup.stop_price:,.8g}",
        f"Take-profit:     {target_text}",
        "",
        f"Current regime:  {setup.regime}",
        f"OOS trades:      {s.os_trades}",
        (
            f"OOS win rate:    {s.win_rate * 100:.1f}% "
            f"(95% CI {s.win_rate_lower * 100:.1f}-{s.win_rate_upper * 100:.1f}%)"
        ),
        f"Expectancy:      {s.expectancy_r:+.3f} R per trade",
        f"Profit factor:   {s.profit_factor:.2f}",
        f"Deflated Sharpe: {s.deflated_sharpe:.3f}",
        f"Validated on:    {s.os_trades} trades over {s.history_days:.0f} days of history",
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def format_alert_payload(setup: Setup) -> dict[str, Any]:
    """Structured form, for logs, CSV and the /signals command."""
    s = setup.strategy
    return {
        "symbol": s.symbol,
        "market": s.market,
        "timeframe": s.timeframe,
        "strategy": s.strategy,
        "side": setup.side_label,
        "entry_reference": setup.reference_price,
        "stop_loss": setup.stop_price,
        "take_profit": setup.target_price,
        "regime": setup.regime,
        "os_trades": s.os_trades,
        "win_rate": s.win_rate,
        "win_rate_ci": f"{s.win_rate_lower:.4f}-{s.win_rate_upper:.4f}",
        "expectancy_r": s.expectancy_r,
        "profit_factor": s.profit_factor,
        "deflated_sharpe": s.deflated_sharpe,
        "disclaimer": DISCLAIMER,
    }


def format_status(
    *, live: int, expired: int, disabled: int, recent_signals: int, dry_run: bool
) -> str:
    mode = "DRY RUN" if dry_run else "LIVE"
    return "\n".join(
        [
            f"bitget-signal-bot [{mode}]",
            f"Approved strategies live: {live}",
            f"Expired: {expired}   Disabled: {disabled}",
            f"Signals logged (recent): {recent_signals}",
            "",
            "Notify-only: this bot never places orders.",
        ]
    )
