"""Background sync jobs for symbols added from the dashboard.

A 15m backfill takes ~700 pages, so syncing inline would block the request for
minutes. Jobs run on a single worker thread with a job registry the UI polls.

Safety properties:
- Only symbols present in the cached exchange catalog may be queued. The catalog
  is the allow-list, so no request can introduce an arbitrary symbol name.
- Jobs write only to the data directory, only under the market/symbol/interval
  layout the rest of the project already uses.
- Nothing here reads credentials or touches the execution package.
- One worker at a time, so a queue of symbols cannot hammer the API.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bot.data.catalog import Catalog, get_catalog
from bot.data.client import BitgetClient
from bot.data.symbols import Market
from bot.data.sync import sync_symbol

logger = logging.getLogger(__name__)

VALID_TIMEFRAMES = {"15m", "1H", "4H", "1D"}
MAX_BACKFILL_DAYS = 3650
MAX_QUEUE = 50


@dataclass(slots=True)
class Job:
    id: str
    market: str
    symbol: str
    timeframe: str
    backfill_days: int
    status: str = "queued"  # queued | running | done | error
    bars: int = 0
    pages: int = 0
    truncated: bool = False
    error: str = ""
    started_at: str = ""
    finished_at: str = ""

    def as_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "market": self.market,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "status": self.status,
            "bars": self.bars,
            "pages": self.pages,
            "truncated": self.truncated,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class SyncService:
    """Single-worker queue so API load stays predictable."""

    data_root: Path
    jobs: dict[str, Job] = field(default_factory=dict)
    _queue: queue.Queue[str] = field(default_factory=queue.Queue)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _thread: threading.Thread | None = None

    # ------------------------------------------------------------------ setup

    def _ensure_worker(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="symbol-sync", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ queue

    def enqueue(self, *, market: str, symbol: str, timeframe: str, backfill_days: int) -> Job:
        """Validate against the catalog, then queue the sync."""
        if timeframe not in VALID_TIMEFRAMES:
            raise ValueError(f"unsupported timeframe {timeframe!r}")
        if not 1 <= backfill_days <= MAX_BACKFILL_DAYS:
            raise ValueError(f"backfill_days must be between 1 and {MAX_BACKFILL_DAYS}")
        if market not in {m.value for m in Market}:
            raise ValueError(f"unsupported market {market!r}")

        catalog: Catalog = get_catalog(self.data_root, allow_refresh=True)
        entry = catalog.find(market, symbol)
        if entry is None:
            raise ValueError(
                f"{symbol} on {market} is not in the exchange listing. "
                f"Refresh the catalog if it was listed recently."
            )

        with self._lock:
            if (
                len([j for j in self.jobs.values() if j.status in {"queued", "running"}])
                >= MAX_QUEUE
            ):
                raise ValueError(f"queue is full ({MAX_QUEUE} jobs); wait for it to drain")
            job = Job(
                id=uuid.uuid4().hex[:12],
                market=market,
                symbol=entry.symbol,
                timeframe=timeframe,
                backfill_days=backfill_days,
            )
            self.jobs[job.id] = job

        self._queue.put(job.id)
        self._ensure_worker()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self.jobs.get(job_id)

    def recent(self, limit: int = 20) -> list[Job]:
        with self._lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.started_at or "\uffff", reverse=True)
        return jobs[:limit]

    def pending(self) -> int:
        with self._lock:
            return len([j for j in self.jobs.values() if j.status in {"queued", "running"}])

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self.get(job_id)
            if job is None:
                continue
            job.status = "running"
            job.started_at = datetime.now(UTC).isoformat()
            try:
                self._execute(job)
                job.status = "error" if job.error else "done"
            except Exception as exc:
                logger.exception("sync job %s failed", job.id)
                job.status = "error"
                job.error = str(exc)
            finally:
                job.finished_at = datetime.now(UTC).isoformat()
                self._queue.task_done()

    def _execute(self, job: Job) -> None:
        catalog = get_catalog(self.data_root, allow_refresh=False)
        entry = catalog.find(job.market, job.symbol)
        if entry is None:
            job.error = "symbol disappeared from the catalog"
            return

        # Reconstruct the Instrument shape sync_symbol expects.
        from bot.data.symbols import AssetClass, Instrument

        instrument = Instrument(
            symbol=entry.symbol,
            market=Market(job.market),
            base_coin=entry.base_coin,
            quote_coin=entry.quote_coin,
            asset_class=AssetClass(entry.asset_class),
            instrument_type=entry.asset_class,
            status="online",
            launch_ms=entry.launch_ms,
            full_name=entry.full_name,
            market_region=entry.market_region,
            is_reality=entry.is_reality,
        )

        with BitgetClient(max_per_second=8.0) as client:
            now_ms = client.server_time()
            result = sync_symbol(
                client,
                instrument,
                job.timeframe,
                root=self.data_root,
                now_ms=now_ms,
                backfill_days=job.backfill_days,
                max_pages=1500,
            )
        job.bars = result.rows_after
        job.pages = result.pages
        job.truncated = result.truncated
        if not result.ok:
            job.error = result.skipped_reason or "sync skipped"


def build_service(data_root: Path) -> SyncService:
    """One service per process, keyed by data root."""
    global _SERVICE
    if _SERVICE is None or _SERVICE.data_root != data_root:
        _SERVICE = SyncService(data_root=data_root)
    return _SERVICE


_SERVICE: SyncService | None = None
