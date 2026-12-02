"""Cross-language bit-compatibility tests between C99, Python, and Mobile JS (docs/engine.js)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from blackhole.archive import compress_bytes, decompress_bytes
from blackhole.cmix import cmix_compress, prank_forward

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENGINE_JS = _REPO_ROOT / "docs" / "engine.js"


def _run_node(script: str, stdin_bytes: bytes = b"") -> bytes:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(_REPO_ROOT),
        check=True,
    )
    return proc.stdout


def test_js_cmix_is_bit_identical_to_c_and_python() -> None:
    sample = b'{"ts":"2026-12-02T00:00:00Z","svc":"quant","ok":true}\n' * 30
    py_c_comp = cmix_compress(sample)
    js_comp = _run_node(
        f"""
        import fs from "node:fs";
        import {{ cmixCompress, cmixDecompress }} from {_ENGINE_JS.as_uri()!r};
        const input = new Uint8Array(fs.readFileSync(0));
        const comp = cmixCompress(input);
        const dec = cmixDecompress(comp, input.length);
        if (Buffer.compare(Buffer.from(dec), Buffer.from(input)) !== 0) process.exit(2);
        process.stdout.write(Buffer.from(comp));
        """,
        stdin_bytes=sample,
    )
    assert js_comp == py_c_comp


def test_js_and_python_bh01_archives_interoperate() -> None:
    csv_data = (
        "id,node,temp,flag\n"
        + "".join(f"{i},n{i % 4},{20 + i % 7},OK\n" for i in range(120))
    ).encode("utf-8")

    # 1. Compress in JS (Mobile PWA engine) -> decompress in Python CLI engine
    js_archive = _run_node(
        f"""
        import fs from "node:fs";
        import {{ compressBytesBH01 }} from {_ENGINE_JS.as_uri()!r};
        const input = new Uint8Array(fs.readFileSync(0));
        const res = await compressBytesBH01(input, "singularity", "telemetry.csv");
        process.stdout.write(Buffer.from(res.archive));
        """,
        stdin_bytes=csv_data,
    )
    assert decompress_bytes(js_archive) == csv_data

    # 2. Compress in Python (cmix mode) -> decompress in JS (Mobile PWA engine)
    py_archive = compress_bytes(csv_data, mode="cmix", filename="telemetry.csv")
    js_restored = _run_node(
        f"""
        import fs from "node:fs";
        import {{ decompressBytesBH01 }} from {_ENGINE_JS.as_uri()!r};
        const arc = new Uint8Array(fs.readFileSync(0));
        const res = await decompressBytesBH01(arc);
        process.stdout.write(Buffer.from(res.data));
        """,
        stdin_bytes=py_archive,
    )
    assert js_restored == csv_data


def test_js_and_python_pred2_interoperate() -> None:
    import struct

    vals = [((i * i * 1337 + i * 777 + 42) & 0xFFFFFFFF) for i in range(2048)]
    poly_bytes = struct.pack(f"<{len(vals)}I", *vals) + b"\x11\x22"

    js_archive = _run_node(
        f"""
        import fs from "node:fs";
        import {{ compressBytesBH01 }} from {_ENGINE_JS.as_uri()!r};
        const input = new Uint8Array(fs.readFileSync(0));
        const res = await compressBytesBH01(input, "balanced", "poly.bin");
        process.stdout.write(Buffer.from(res.archive));
        """,
        stdin_bytes=poly_bytes,
    )
    assert len(js_archive) < 512
    assert decompress_bytes(js_archive) == poly_bytes

    py_archive = compress_bytes(poly_bytes, mode="cmix", filename="poly.bin")
    js_restored = _run_node(
        f"""
        import fs from "node:fs";
        import {{ decompressBytesBH01 }} from {_ENGINE_JS.as_uri()!r};
        const arc = new Uint8Array(fs.readFileSync(0));
        const res = await decompressBytesBH01(arc);
        process.stdout.write(Buffer.from(res.data));
        """,
        stdin_bytes=py_archive,
    )
    assert js_restored == poly_bytes


def test_js_prank_and_predict_mode_bit_exact() -> None:
    code = (
        b"def predict_next(ctx, weights):\n"
        b"    return sum(c * w for c, w in zip(ctx, weights))\n"
    ) * 40

    py_prank = prank_forward(code)
    js_prank = _run_node(
        f"""
        import fs from "node:fs";
        import {{ prankForward, prankInverse }} from {_ENGINE_JS.as_uri()!r};
        const input = new Uint8Array(fs.readFileSync(0));
        const enc = prankForward(input);
        const dec = prankInverse(enc);
        if (Buffer.compare(Buffer.from(dec), Buffer.from(input)) !== 0) process.exit(2);
        process.stdout.write(Buffer.from(enc));
        """,
        stdin_bytes=code,
    )
    assert js_prank == py_prank

    js_arc = _run_node(
        f"""
        import fs from "node:fs";
        import {{ compressBytesBH01 }} from {_ENGINE_JS.as_uri()!r};
        const input = new Uint8Array(fs.readFileSync(0));
        const res = await compressBytesBH01(input, "predict", "code.py");
        if (res.stats.top1HitPct < 80) process.exit(3);
        process.stdout.write(Buffer.from(res.archive));
        """,
        stdin_bytes=code,
    )
    assert decompress_bytes(js_arc) == code

    py_arc = compress_bytes(code, mode="predict", filename="code.py")
    js_dec = _run_node(
        f"""
        import fs from "node:fs";
        import {{ decompressBytesBH01 }} from {_ENGINE_JS.as_uri()!r};
        const arc = new Uint8Array(fs.readFileSync(0));
        const res = await decompressBytesBH01(arc);
        process.stdout.write(Buffer.from(res.data));
        """,
        stdin_bytes=py_arc,
    )
    assert js_dec == code
