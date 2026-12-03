"""Scheduler: run the scanner at each candle close, and maintenance nightly.

APScheduler is used with an explicit timezone and coalescing so a machine waking
from sleep does not fire a burst of missed jobs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger(__name__)

# Minutes past the hour at which each timeframe's candle is safely closed.
# A small grace period avoids racing the exchange's own settlement.
CLOSE_OFFSET_MINUTES = {"1H": 1, "4H": 1, "1D": 5}


@dataclass(frozen=True, slots=True)
class JobSpec:
    """A named scheduled job with a human-readable schedule description."""

    name: str
    trigger: str
    description: str


def timeframe_trigger(timeframe: str) -> CronTrigger:
    """Cron trigger that fires just after each candle close for a timeframe."""
    offset = CLOSE_OFFSET_MINUTES.get(timeframe, 1)
    if timeframe == "1D":
        # Bitget's daily candle is UTC+8 aligned (observed), i.e. 00:00 UTC+8.
        # Firing at 16:0x UTC covers that boundary.
        return CronTrigger(hour=16, minute=offset, timezone="UTC")
    if timeframe == "4H":
        return CronTrigger(hour="0,4,8,12,16,20", minute=offset, timezone="UTC")
    if timeframe == "1H":
        return CronTrigger(minute=offset, timezone="UTC")
    raise ValueError(f"no candle-close schedule for timeframe {timeframe!r}")


def build_scheduler(
    *,
    timeframes: list[str],
    scan_job,
    maintenance_job=None,
    cooldown_minutes: int = 240,
) -> BlockingScheduler:
    """Wire the scan (per timeframe) and optional maintenance jobs."""
    scheduler = BlockingScheduler(timezone="UTC")

    for timeframe in timeframes:
        scheduler.add_job(
            scan_job,
            trigger=timeframe_trigger(timeframe),
            id=f"scan_{timeframe}",
            name=f"scan {timeframe} at candle close",
            kwargs={"timeframe": timeframe},
            # A laptop asleep at the close should run the job once on wake, not
            # replay every missed run.
            coalesce=True,
            max_instances=1,
            misfire_grace_time=900,
            replace_existing=True,
        )

    if maintenance_job is not None:
        scheduler.add_job(
            maintenance_job,
            trigger=IntervalTrigger(hours=6),
            id="maintenance",
            name="expire stale approvals, resolve paper outcomes, check drift",
            coalesce=True,
            max_instances=1,
            replace_existing=True,
        )

    return scheduler


def describe_schedule(timeframes: list[str]) -> list[JobSpec]:
    jobs = [
        JobSpec(f"scan_{tf}", str(timeframe_trigger(tf)), f"scan {tf} after each candle close")
        for tf in timeframes
    ]
    jobs.append(JobSpec("maintenance", "every 6 hours", "expiry, outcomes, drift check"))
    return jobs


def next_run_preview(timeframes: list[str], now: datetime | None = None) -> list[tuple[str, str]]:
    """Human-readable next-run times, useful for /status and README checks."""
    now = now or datetime.now(tz=timeframe_trigger(timeframes[0]).timezone)
    out: list[tuple[str, str]] = []
    for timeframe in timeframes:
        trigger = timeframe_trigger(timeframe)
        upcoming = trigger.get_next_fire_time(None, now - timedelta(seconds=1))
        out.append((timeframe, upcoming.isoformat() if upcoming else "unknown"))
    return out
