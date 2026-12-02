"""Tests for the BlackHole mobile web & boost API server (`bh serve`)."""

import json
import threading
import urllib.error
import urllib.request

from blackhole.server import create_server


def test_server_pwa_and_boost_roundtrip() -> None:
    server, port = create_server(host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert b"BLACKHOLE" in resp.read()

        with urllib.request.urlopen(f"{base}/api/health") as resp:
            info = json.loads(resp.read().decode("utf-8"))
            assert info["ok"] is True

        raw = b'{"k":1,"v":"alpha"}\n' * 120
        req = urllib.request.Request(
            f"{base}/api/compress?mode=singularity&name=test.ndjson",
            data=raw,
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            bh_bytes = resp.read()
            stats = json.loads(resp.headers["X-BlackHole-Stats"])
            assert stats["ratio"] > 5.0
            assert len(bh_bytes) < len(raw)

        req_dec = urllib.request.Request(
            f"{base}/api/decompress",
            data=bh_bytes,
            method="POST",
        )
        with urllib.request.urlopen(req_dec) as resp:
            assert resp.status == 200
            assert resp.read() == raw

        # Path traversal attempt must fail
        try:
            urllib.request.urlopen(f"{base}/../pyproject.toml")
            assert False, "Expected HTTP error on path traversal"
        except urllib.error.HTTPError as exc:
            assert exc.code in (403, 404)
    finally:
        server.shutdown()
        server.server_close()
