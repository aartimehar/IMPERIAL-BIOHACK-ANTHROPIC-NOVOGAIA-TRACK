"""Local web viewer for the pipeline: watch each stage work on any image.

    uv run biohack-web                 # http://127.0.0.1:8000
    uv run biohack-web --port 8080

Run it from the repository root, like the other commands. It serves only
to this machine by default and makes no network calls of its own: images
and results are read from `data/` and `submission_files/` at request time,
so nothing from the data is ever written into the site's files.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from biohack.web import backend

STATIC = Path(__file__).parent / "static"


class Handler(BaseHTTPRequestHandler):
    server_version = "biohack-web"

    def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if url.path.startswith("/static/"):
                return self._static(url.path.removeprefix("/static/"))
            if url.path == "/api/status":
                return self._json(backend.status())
            if url.path == "/api/image":
                src = backend.source(query.get("source", "data"))
                return self._file(backend.image_path(src, query.get("name", "")), cache=True)
            route = API.get(url.path)
            if route is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such page")
            src = backend.source(query.get("source", "data"))
            return self._json(route(src, query))
        except (KeyError, FileNotFoundError) as error:
            return self._error(HTTPStatus.NOT_FOUND, str(error))
        except Exception as error:  # noqa: BLE001 - report it to the page
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        """Accept one uploaded figure: the raw file bytes, name in the query."""
        url = urlparse(self.path)
        if url.path != "/api/upload":
            return self._error(HTTPStatus.NOT_FOUND, "no such page")
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > backend.MAX_UPLOAD_BYTES:
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "file is too large")
            name = backend.save_upload(self.rfile.read(length), query.get("name", "upload"))
            return self._json({"source": "upload", "name": name})
        except ValueError as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # noqa: BLE001 - report it to the page
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    def _static(self, relative: str) -> None:
        path = (STATIC / relative).resolve()
        if STATIC.resolve() not in path.parents or not path.is_file():
            return self._error(HTTPStatus.NOT_FOUND, "no such file")
        self._file(path)

    def _file(self, path: Path, cache: bool = False) -> None:
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload) -> None:
        body = json.dumps(payload, default=_jsonable).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str) -> None:
        body = json.dumps({"error": message}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if "/api/" in self.path and "/api/image" not in self.path:
            super().log_message(format, *args)


def _jsonable(value):
    """NumPy scalars and arrays sneak into results; make them plain JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _images(src):
    """Every image, its spectrum IDs, and the confidence tier of each answer."""
    details = backend.answer_details(src)
    images = []
    for name in backend.list_images(src):
        ids = backend.ids_for_image(src, name)
        images.append({"name": name, "ids": ids, "tiers": [details.get(i, {}).get("tier", "") for i in ids]})
    return {"images": images}


API = {
    "/api/overview": lambda src, q: backend.overview(src),
    "/api/images": lambda src, q: _images(src),
    "/api/trace": lambda src, q: backend.trace_image(src, q.get("name", "")),
    "/api/identify": lambda src, q: backend.identify(src, q.get("id", "")),
    "/api/denovo": lambda src, q: backend.denovo(src, q.get("id", "")),
    "/api/binders": lambda src, q: backend.binders(src),
    "/api/poses": lambda src, q: backend.poses(src),
}


def _warm_in_background() -> None:
    """Extract the example figures now, so the demo opens instantly later.

    One worker thread, lowest priority work: the first page view should not
    wait behind it, and a failure here is not worth a message.
    """

    def warm() -> None:
        src = backend.source("example")
        for name in backend.list_images(src):
            try:
                backend.trace_image(src, name)
            except Exception:  # noqa: BLE001 - warming is best effort
                return

    threading.Thread(target=warm, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: this machine only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-library", action="store_true", help="skip loading the reference library")
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    parser.add_argument("--no-warm", action="store_true", help="skip extracting the example figures at startup")
    arguments = parser.parse_args()

    if not arguments.no_library:
        backend.reference.start()
    if not arguments.no_warm:
        _warm_in_background()
    server = ThreadingHTTPServer((arguments.host, arguments.port), Handler)
    url = f"http://{arguments.host}:{arguments.port}/"
    print(f"biohack viewer on {url}  (Ctrl+C to stop)", flush=True)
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
