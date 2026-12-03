"""Thinker admin: a local, read-only web view of registered providers, models and their metadata.

    admin/thinker-admin [--port 8790] [--no-open] [--registry PATH] [--catalog PATH]

Serves on 127.0.0.1 only, GET only, no login (nothing to protect: no credentials or environment variables are
read). Every page load re-reads the registry and the model catalog, so it always shows current data. Requests
whose Host is not this loopback address are refused (blocks DNS-rebinding pages from reading it).
"""
from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import data

STATIC = Path(__file__).resolve().parent / "static"
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.css": ("app.css", "text/css; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8")}
HEADERS = {"Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                                      "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}


def make_handler(registry: Path, catalog: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ThinkerAdmin/0.1"

        def log_message(self, *args):
            return

        def _send(self, status: int, body: bytes, ctype: str = "text/plain; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in HEADERS.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _host_ok(self) -> bool:
            port = self.server.server_address[1]
            return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):  # noqa: N802
            if not self._host_ok():
                return self._send(421, b"misdirected request\n")
            path = self.path.split("?", 1)[0]
            if path == "/api/catalog":
                try:
                    body = json.dumps(data.load(registry, catalog), indent=1).encode()
                except Exception as exc:  # noqa: BLE001 - report, keep serving
                    return self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
                return self._send(200, body, "application/json")
            if path == "/healthz":
                return self._send(200, b"ok\n")
            if path in FILES:
                name, ctype = FILES[path]
                return self._send(200, (STATIC / name).read_bytes(), ctype)
            return self._send(404, b"not found\n")

        do_HEAD = do_GET

        def _refuse(self):
            self._send(405, b"read-only\n")

        do_POST = do_PUT = do_DELETE = do_PATCH = _refuse

    return Handler


def serve(port: int = 8790, registry: Path = data.REGISTRY_PATH, catalog: Path = data.CATALOG_PATH):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(Path(registry), Path(catalog)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser("thinker-admin", description="Local read-only view of Thinker providers and models")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--registry", type=Path, default=data.REGISTRY_PATH, help="route catalog (spec/registry.yaml)")
    p.add_argument("--catalog", type=Path, default=data.CATALOG_PATH, help="model metadata catalog")
    p.add_argument("--no-open", action="store_true", help="do not open a browser")
    a = p.parse_args(argv)
    try:
        server = serve(a.port, a.registry, a.catalog)
    except OSError as exc:
        print(f"cannot listen on 127.0.0.1:{a.port}: {exc.strerror} (try --port)")
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Thinker admin: {url}  (read-only, loopback only; Ctrl+C to stop)")
    if not a.no_open:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
