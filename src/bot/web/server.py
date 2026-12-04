"""Read-only dashboard server.

Built on the standard library's http.server on purpose: no web framework and no
transitive dependencies, matching the project's preference for an auditable
surface. It binds to localhost by default.

Hard rules enforced here, because a dashboard that can mutate state is a trading
interface by accident:
- GET only. POST/PUT/DELETE/PATCH return 405 and are never routed.
- The only files served are .html/.csv inside the reports directory, resolved
  with Path.resolve() and checked against that directory so `..` cannot escape.
- No request parameter is ever used to build a path without that check.
"""

from __future__ import annotations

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

    def __init__(self, address, *, state_factory, reports_dir: Path, docs_dir: Path) -> None:
        super().__init__(address, DashboardHandler)
        self.state_factory = state_factory
        self.reports_dir = Path(reports_dir).resolve()
        self.docs_dir = Path(docs_dir).resolve()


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

    def _reject(self) -> None:
        self._text(HTTPStatus.METHOD_NOT_ALLOWED, "dashboard is read-only (GET only)")

    do_POST = do_PUT = do_DELETE = do_PATCH = _reject

    def log_message(self, fmt: str, *args) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)


def serve(
    *,
    state_factory,
    reports_dir: Path,
    docs_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create (but do not start) the server, so callers control the lifecycle."""
    return DashboardServer(
        (host, port),
        state_factory=state_factory,
        reports_dir=reports_dir,
        docs_dir=docs_dir or Path("docs"),
    )


def serve_in_background(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, name="dashboard", daemon=True)
    thread.start()
    return thread


def default_state_factory(*, registry_url: str, data_root: Path, reports_dir: Path):
    def factory():
        return build_state(registry_url=registry_url, data_root=data_root, reports_dir=reports_dir)

    return factory
