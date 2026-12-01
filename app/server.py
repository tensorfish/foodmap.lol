#!/usr/bin/env python3
"""Lightweight zero-dependency static server with gzip compression for foodmap.lol."""

import gzip
import os
import posixpath
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

PUBLIC_DIR = Path(__file__).resolve().parent / "public"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "4400"))

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".bin": "application/octet-stream",
    ".fbin": "application/octet-stream",
    ".gz": "application/gzip",
    ".txt": "text/plain; charset=utf-8",
}

COMPRESSIBLE = {".html", ".css", ".js", ".mjs", ".json", ".svg", ".bin", ".fbin", ".txt"}


def resolve_safe_path(url_pathname: str) -> Path | None:
    try:
        decoded = unquote(url_pathname)
    except Exception:
        return None
    norm = posixpath.normpath("/" + decoded.lstrip("/"))
    rel = "index.html" if norm == "/" else norm.lstrip("/")
    full_path = (PUBLIC_DIR / rel).resolve()
    try:
        full_path.relative_to(PUBLIC_DIR.resolve())
    except ValueError:
        return None
    return full_path


class FlavorAtlasHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._serve(head_only=False)

    def do_HEAD(self) -> None:
        self._serve(head_only=True)

    def _serve(self, head_only: bool) -> None:
        pathname = urlsplit(self.path).path or "/"
        file_path = resolve_safe_path(pathname)
        if file_path is None:
            self._send_text(400, "Bad Request")
            return

        if file_path.is_dir():
            file_path = file_path / "index.html"

        if not file_path.is_file():
            if not Path(pathname).suffix and not pathname.startswith("/model/"):
                fallback = PUBLIC_DIR / "index.html"
                if fallback.is_file():
                    file_path = fallback
                else:
                    self._send_text(404, "Not Found")
                    return
            else:
                self._send_text(404, "Not Found")
                return

        ext = file_path.suffix.lower()
        content_type = MIME_TYPES.get(ext, "application/octet-stream")
        raw = file_path.read_bytes()

        accept_encoding = self.headers.get("Accept-Encoding", "")
        should_gzip = ext in COMPRESSIBLE and len(raw) > 1024 and "gzip" in accept_encoding.lower()
        payload = gzip.compress(raw, compresslevel=6) if should_gzip else raw

        is_immutable_data = f"{os.sep}model{os.sep}" in str(file_path) and ext in {".bin", ".fbin", ".json"}
        cache_control = "public, max-age=3600" if is_immutable_data else "no-cache"

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Raw-Length", str(len(raw)))
        if should_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if not head_only:
            self.wfile.write(payload)

    def _send_text(self, code: int, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), FlavorAtlasHandler)
    print(f"foodmap.lol server running at http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
