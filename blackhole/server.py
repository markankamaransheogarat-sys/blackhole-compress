"""Local HTTP server exposing the BlackHole Mobile PWA + C99/LZMA2 boost API."""

from __future__ import annotations

import json
import mimetypes
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Tuple
from urllib.parse import parse_qs, urlparse

from . import __version__
from .archive import compress_bytes, decompress_bytes, inspect_archive
from .cmix import has_c_kernel
from .errors import BlackHoleError

_DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
_MAX_BODY_BYTES = 64 * 1024 * 1024
_VALID_MODES = {"fast", "balanced", "singularity", "cmix", "predict"}


class _BlackHoleHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(
                HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length required"}
            )
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return None
        if length < 0 or length > _MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Payload exceeds {_MAX_BODY_BYTES} bytes limit"},
            )
            return None
        return self.rfile.read(length)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "version": __version__,
                    "c_kernel": has_c_kernel(),
                },
            )
            return

        rel = parsed.path.lstrip("/") or "index.html"
        docs_root = _DOCS_DIR.resolve()
        target = (docs_root / rel).resolve()
        if target != docs_root and docs_root not in target.parents:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".webmanifest":
            ctype = "application/manifest+json"
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/compress":
            body = self._read_body()
            if body is None:
                return
            qs = parse_qs(parsed.query)
            mode = qs.get("mode", ["balanced"])[0]
            if mode not in _VALID_MODES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": f"Invalid mode: {mode}"}
                )
                return
            name = Path(qs.get("name", ["data.bin"])[0]).name or "data.bin"
            try:
                blob = compress_bytes(body, mode=mode, filename=name)  # type: ignore[arg-type]
                stats = inspect_archive(blob)
            except BlackHoleError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            meta = {
                "ratio": stats.ratio,
                "space_saved_pct": stats.space_saved_pct,
                "dedup_saved_bytes": stats.dedup_saved_bytes,
                "pipelines": stats.pipelines,
                "sha256_hex": stats.sha256_hex,
            }
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("X-BlackHole-Stats", json.dumps(meta))
            self.end_headers()
            self.wfile.write(blob)
            return

        if parsed.path == "/api/decompress":
            body = self._read_body()
            if body is None:
                return
            try:
                raw = decompress_bytes(body)
            except BlackHoleError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def create_server(
    host: str = "0.0.0.0", port: int = 8787
) -> Tuple[ThreadingHTTPServer, int]:
    """Create and bind the BlackHole mobile web server."""
    server = ThreadingHTTPServer((host, port), _BlackHoleHandler)
    actual_port = int(server.server_address[1])
    return server, actual_port


def serve_forever(host: str = "0.0.0.0", port: int = 8787) -> None:
    """Run the BlackHole mobile web server until interrupted."""
    server, actual_port = create_server(host=host, port=port)
    print(f"BlackHole Mobile Studio listening on http://{host}:{actual_port}")
    print(
        f"C99 context-mixing kernel: {'ACTIVE' if has_c_kernel() else 'python-fallback'}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
