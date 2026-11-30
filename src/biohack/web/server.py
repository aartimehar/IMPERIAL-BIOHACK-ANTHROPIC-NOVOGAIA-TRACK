"""PeakLift server: the API, plus the website for running everything locally.

    uv run peaklift                      # http://127.0.0.1:8000, site and API together
    uv run peaklift --port 8080 --open

In production the website is static (Vercel) and this server is only its
API, in a container with Tesseract (see Dockerfile). The API is stateless:
nothing a visitor sends is written anywhere that outlives the request.

Environment:
    HOST, PORT               where to listen (hosts set these)
    PEAKLIFT_ALLOWED_ORIGINS comma-separated origins allowed to call the API
                             from a browser, e.g. https://peaklift.vercel.app
                             ("*" for any; default: same origin only)
    PEAKLIFT_RATE_LIMIT      requests per visitor address per 10 minutes (default 240)

Endpoints:
    GET  /api/health                  what this server can do
    POST /api/read?name=fig.png       body: PNG/JPEG bytes -> extraction
    POST /api/pdf?name=report.pdf     body: PDF bytes -> its spectrum figures as PNG
    POST /api/formula                 body: JSON spectrum -> candidate formulas
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import time
import webbrowser
from collections import defaultdict, deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from biohack.web import api

STATIC = Path(__file__).parent / "static"
WINDOW_SECONDS = 600
MAX_JSON_BYTES = 1024 * 1024

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'self'"
    ),
}


class _RateLimit:
    """Sliding-window request counter per client address."""

    def __init__(self, limit: int, window: float = WINDOW_SECONDS):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and hits[0] < now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 50_000:  # forget idle addresses
                for key in [k for k, v in self._hits.items() if not v]:
                    del self._hits[key]
            return True


class Config:
    allowed_origins: set[str] = set()
    any_origin = False
    limit = _RateLimit(240)
    debug = False


class Handler(BaseHTTPRequestHandler):
    server_version = "peaklift"
    sys_version = ""

    # ------------------------------------------------------------- routing

    def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path == "/api/health":
            return self._json(api.health())
        if url.path.startswith("/api/"):
            return self._error(HTTPStatus.NOT_FOUND, "no such endpoint")
        # The website, for running locally or from one container.
        relative = url.path.lstrip("/") or "index.html"
        path = (STATIC / relative).resolve()
        if STATIC.resolve() not in path.parents or not path.is_file():
            path = STATIC / "index.html"  # client-side routes
        return self._file(path)

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        length = int(self.headers.get("Content-Length") or 0)
        try:
            if length <= 0:
                raise ValueError("the request has no body")
            if length > api.MAX_UPLOAD_BYTES:
                self.close_connection = True
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "the file is larger than 25 MB")
            if not Config.limit.allow(self._client()):
                self.close_connection = True
                return self._error(HTTPStatus.TOO_MANY_REQUESTS, "Too many requests. Please wait a few minutes.")
            if url.path == "/api/read":
                return self._json(api.read_figure(self.rfile.read(length), query.get("name", "figure")))
            if url.path == "/api/pdf":
                return self._json(api.split_pdf(self.rfile.read(length), query.get("name", "document")))
            if url.path == "/api/formula":
                if length > MAX_JSON_BYTES:
                    raise ValueError("the spectrum is too large")
                return self._json(api.formula(json.loads(self.rfile.read(length))))
            return self._error(HTTPStatus.NOT_FOUND, "no such endpoint")
        except (ValueError, json.JSONDecodeError) as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # noqa: BLE001 - report without internals
            self.log_error("internal error on %s: %s: %s", url.path, type(error).__name__, error)
            message = f"{type(error).__name__}: {error}" if Config.debug else "Something went wrong reading that file."
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, message)

    # ------------------------------------------------------------- helpers

    def _client(self) -> str:
        # Behind a proxy, the proxy appends the address it saw last; earlier
        # entries are whatever the client claimed, so they're ignored.
        forwarded = self.headers.get("X-Forwarded-For", "")
        return forwarded.split(",")[-1].strip() or self.client_address[0]

    def _cors(self) -> None:
        origin = self.headers.get("Origin", "")
        if origin and (Config.any_origin or origin in Config.allowed_origins):
            self.send_header("Access-Control-Allow-Origin", "*" if Config.any_origin else origin)
            self.send_header("Vary", "Origin")

    def _headers(self, status: HTTPStatus, content_type: str, length: int, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self._cors()
        self.end_headers()

    def _file(self, path: Path) -> None:
        body = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix in (".js", ".mjs"):
            mime = "text/javascript"
        cache = "no-cache" if path.suffix in (".html", ".js", ".css", ".json") else "public, max-age=86400"
        self._headers(HTTPStatus.OK, mime, len(body), cache)
        self.wfile.write(body)

    def _json(self, payload) -> None:
        body = json.dumps(payload, default=_jsonable).encode()
        self._headers(HTTPStatus.OK, "application/json", len(body))
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str) -> None:
        body = json.dumps({"error": message}).encode()
        self._headers(status, "application/json", len(body))
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if "/api/" in self.path:
            super().log_message(format, *args)


def _jsonable(value):
    """NumPy scalars and arrays sneak into results; make them plain JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def configure(origins: str, rate_limit: int, debug: bool = False) -> None:
    items = {o.strip().rstrip("/") for o in origins.split(",") if o.strip()}
    Config.any_origin = "*" in items
    Config.allowed_origins = items - {"*"}
    Config.limit = _RateLimit(rate_limit)
    Config.debug = debug


def main() -> None:
    parser = argparse.ArgumentParser(description="PeakLift: spectrum figures to data.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="interface to bind (default: this machine only)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--allow-origin", default=os.environ.get("PEAKLIFT_ALLOWED_ORIGINS", ""),
                        help="origins allowed to call the API from a browser (comma-separated, or *)")
    parser.add_argument("--rate-limit", type=int, default=int(os.environ.get("PEAKLIFT_RATE_LIMIT", "240")))
    parser.add_argument("--debug", action="store_true", help="show error details in API responses")
    parser.add_argument("--open", action="store_true", help="open the site in a browser")
    arguments = parser.parse_args()
    configure(arguments.allow_origin, arguments.rate_limit, arguments.debug)

    # On Windows, address reuse lets a second server bind a port that's
    # already serving, and the first one keeps answering. Fail loudly instead.
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
    try:
        server = ThreadingHTTPServer((arguments.host, arguments.port), Handler)
    except OSError as error:
        raise SystemExit(f"Port {arguments.port} is already in use ({error}). Try --port {arguments.port + 1}.") from error
    server.daemon_threads = True
    shown = "127.0.0.1" if arguments.host in ("0.0.0.0", "") else arguments.host
    url = f"http://{shown}:{arguments.port}/"
    print(f"PeakLift on {url}  (Ctrl+C to stop)", flush=True)
    if arguments.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
