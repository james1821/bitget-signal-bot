"""Read-only dashboard server.

Built on the standard library's http.server on purpose: no web framework and no
transitive dependencies, matching the project's preference for an auditable
surface. It binds to localhost by default.

Hard rules enforced here, because a dashboard that can mutate state is a trading
interface by accident:

- GET is the only method that can change what you see. A small enumerated set of
  POST routes exists: /api/backtest, /api/trade-chart and /api/trade-timeline
  compute from local data, /api/catalog and /api/catalog/refresh read the
  listing, and /api/sync queues a public download. PUT, DELETE and PATCH return
  405, and so does POST on any other path.
- The tester cannot trade, read credentials, or mutate anything. It does not
  import bot.execution or TradingSecrets, and a test asserts that import graph
  stays clean. It writes no files: its only effect is a return value.
- The only files served are .html/.csv inside the reports directory, resolved
  with Path.resolve() and checked against that directory so `..` cannot escape.
- No request parameter is ever used to build a path without that check.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from bot.web import template
from bot.web.state import build_state

logger = logging.getLogger(__name__)

SAFE_SUFFIXES = {".html", ".csv"}


class DashboardServer(ThreadingHTTPServer):
    """Carries the paths the handler needs, so the handler stays stateless."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address,
        *,
        state_factory,
        reports_dir: Path,
        docs_dir: Path,
        data_root: Path,
    ) -> None:
        super().__init__(address, DashboardHandler)
        self.state_factory = state_factory
        self.reports_dir = Path(reports_dir).resolve()
        self.docs_dir = Path(docs_dir).resolve()
        self.data_root = Path(data_root).resolve()


# Every POST route, explicitly enumerated. Anything not listed is a 405, so a
# new endpoint cannot appear by accident.
ROUTES = frozenset(
    {"/api/backtest", "/api/trade-chart", "/api/trade-timeline", "/api/catalog", "/api/catalog/refresh", "/api/sync"}
)


def _route(path: str, payload: dict, server) -> dict:
    """Dispatch a validated POST to its handler.

    All routes are safe by construction: none can trade, read credentials or
    touch the execution package. Two compute from local data, two read the
    catalog, and one queues a public data download.
    """
    from bot.web import tester

    if path == "/api/backtest":
        return tester.handle(payload, data_root=server.data_root)
    if path == "/api/trade-chart":
        return tester.trade_chart(
            payload, data_root=server.data_root, reports_dir=server.reports_dir
        )
    if path == "/api/trade-timeline":
        return tester.trade_timeline(
            payload, data_root=server.data_root, reports_dir=server.reports_dir
        )
    if path == "/api/catalog":
        return tester.catalog_search(payload, data_root=server.data_root)
    if path == "/api/catalog/refresh":
        return tester.catalog_refresh(data_root=server.data_root)
    if path == "/api/sync":
        return _handle_sync(payload, server)
    raise AssertionError(f"unrouted path {path}")


def _handle_sync(payload: dict, server) -> dict:
    """Queue a symbol sync. Validation lives in the service, which checks the
    symbol against the exchange catalog before anything is downloaded."""
    from bot.web import tester
    from bot.web.sync_service import build_service

    if not isinstance(payload, dict):
        raise tester.RequestError("request body must be a JSON object")

    market = str(payload.get("market", "SPOT"))
    symbol = str(payload.get("symbol", "")).upper()
    timeframe = str(payload.get("timeframe", "1D"))
    try:
        backfill_days = int(payload.get("backfill_days", 730))
    except (TypeError, ValueError):
        raise tester.RequestError("backfill_days must be an integer") from None

    service = build_service(server.data_root)
    try:
        job = service.enqueue(
            market=market, symbol=symbol, timeframe=timeframe, backfill_days=backfill_days
        )
    except ValueError as exc:
        raise tester.RequestError(str(exc)) from None
    return {"job": job.as_row(), "pending": service.pending()}


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "bitget-signal-bot-dashboard/0.1"

    # ---------------------------------------------------------------- helpers

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # The dashboard is local and read-only; still, these cost nothing.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data) -> None:
        self._send(HTTPStatus.OK, json.dumps(data, default=str).encode(), "application/json")

    def _text(self, status: int, message: str) -> None:
        self._send(status, message.encode(), "text/plain; charset=utf-8")

    # ------------------------------------------------------------------ routes

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path in {"/", "/index.html"}:
            state = self.server.state_factory()
            self._send(HTTPStatus.OK, template.render(state).encode(), "text/html; charset=utf-8")
            return

        if path == "/api/state":
            self._json(self.server.state_factory())
            return

        if path.startswith("/reports/"):
            self._serve_report(path.removeprefix("/reports/"))
            return

        if path in {"/tour", "/tour.html"}:
            self._serve_tour()
            return

        if path == "/api/sync" or path == "/api/sync/jobs":
            from bot.web.sync_service import build_service

            service = build_service(self.server.data_root)
            self._json(
                {
                    "pending": service.pending(),
                    "jobs": [j.as_row() for j in service.recent(limit=20)],
                }
            )
            return

        self._text(HTTPStatus.NOT_FOUND, "not found")

    def _serve_tour(self) -> None:
        """Serve the static product tour from docs/.

        Read from a fixed path with no user input, so there is nothing to traverse.
        """
        tour = self.server.docs_dir / "tour.html"
        if not tour.is_file():
            self._text(HTTPStatus.NOT_FOUND, "tour not found")
            return
        self._send(HTTPStatus.OK, tour.read_bytes(), "text/html; charset=utf-8")

    def _serve_report(self, raw_name: str) -> None:
        name = unquote(raw_name)
        candidate = (self.server.reports_dir / name).resolve()

        # Resolve first, then verify containment: this defeats `../` and absolute
        # paths regardless of how the request encoded them.
        if not candidate.is_relative_to(self.server.reports_dir):
            self._text(HTTPStatus.FORBIDDEN, "forbidden")
            return
        if candidate.suffix.lower() not in SAFE_SUFFIXES:
            self._text(HTTPStatus.FORBIDDEN, "only .html and .csv may be served")
            return
        if not candidate.is_file():
            self._text(HTTPStatus.NOT_FOUND, "not found")
            return

        content_type = "text/html; charset=utf-8" if candidate.suffix == ".html" else "text/csv"
        self._send(HTTPStatus.OK, candidate.read_bytes(), content_type)

    # ------------------------------------------------------------- compute

    MAX_DRAIN = 4_000_000

    def _drain_body(self) -> None:
        """Consume the ENTIRE request body before replying.

        http.server keeps the connection alive per request. Replying with unread
        bytes still in the socket aborts the connection (WinError 10053), so the
        client sees a network error instead of the status code we sent.

        This reads the full declared length, not a partial cap: draining only part
        of an oversized body leaves the remainder and triggers the same abort. If a
        body is too large to read at all, the connection is closed instead, which
        delivers the error cleanly.
        """
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return
        if length > self.MAX_DRAIN:
            # Refuse to buffer something enormous; closing is the safe delivery.
            self.close_connection = True
            return
        with contextlib.suppress(OSError):
            self.rfile.read(length)

    def do_POST(self) -> None:
        """The one write-method route: a pure backtest computation.

        Not a mutation. It cannot trade, read credentials or write files. Kept
        deliberately narrow: any other POST path is a 405.
        """
        path = urlparse(self.path).path
        if path not in ROUTES:
            self._drain_body()
            self._text(
                HTTPStatus.METHOD_NOT_ALLOWED,
                "only these POST routes exist: " + ", ".join(sorted(ROUTES)),
            )
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 64_000:
            # Drain before replying: an unread body aborts the connection, so the
            # client would see a network error instead of the 400.
            self._drain_body()
            self._text(HTTPStatus.BAD_REQUEST, "request body missing or too large")
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._text(HTTPStatus.BAD_REQUEST, "body must be valid JSON")
            return

        from bot.web import tester

        try:
            result = _route(path, payload, self.server)
        except tester.RequestError as exc:
            self._send(
                HTTPStatus.BAD_REQUEST,
                json.dumps({"error": str(exc)}).encode(),
                "application/json",
            )
            return
        except Exception as exc:
            logger.exception("tester failed")
            self._send(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                json.dumps({"error": f"backtest failed: {exc}"}).encode(),
                "application/json",
            )
            return

        self._json(result)

    def _reject(self) -> None:
        self._drain_body()
        self._text(HTTPStatus.METHOD_NOT_ALLOWED, "dashboard is read-only (GET and one POST)")

    do_PUT = do_DELETE = do_PATCH = _reject

    def log_message(self, fmt: str, *args) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)


def serve(
    *,
    state_factory,
    reports_dir: Path,
    docs_dir: Path | None = None,
    data_root: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create (but do not start) the server, so callers control the lifecycle."""
    return DashboardServer(
        (host, port),
        state_factory=state_factory,
        reports_dir=reports_dir,
        docs_dir=docs_dir or Path("docs"),
        data_root=data_root or Path("data/ohlcv"),
    )


def serve_in_background(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, name="dashboard", daemon=True)
    thread.start()
    return thread


def default_state_factory(*, registry_url: str, data_root: Path, reports_dir: Path):
    def factory():
        return build_state(registry_url=registry_url, data_root=data_root, reports_dir=reports_dir)

    return factory
