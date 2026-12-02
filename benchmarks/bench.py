"""Reproducible benchmark suite comparing BlackHole vs gzip, bzip2, lzma/xz, and zstd."""

from __future__ import annotations

import bz2
import gzip
import json
import lzma
import math
import os
import shutil
import struct
import subprocess
import time
from typing import Callable, Dict, List, Tuple

from blackhole.archive import compress_bytes, decompress_bytes, inspect_archive
from blackhole.cmix import has_c_kernel


def _gen_ndjson_logs(n_rows: int = 1200) -> bytes:
    levels = ["INFO", "INFO", "INFO", "WARN", "ERROR"]
    services = ["auth-edge", "billing-api", "ingest-worker", "search-core"]
    paths = ["/v1/users/me", "/v1/invoices", "/v1/events/batch", "/v1/health"]
    lines = []
    for i in range(n_rows):
        rec = {
            "ts": f"2026-12-01T{10 + (i // 3600) % 12:02d}:{(i // 60) % 60:02d}:{i % 60:02d}.{(i * 137) % 1000:03d}Z",
            "service": services[i % len(services)],
            "level": levels[i % len(levels)],
            "status": 200 if i % 7 else 502,
            "latency_ms": round(4.2 + (i % 47) * 0.35, 2),
            "path": paths[i % len(paths)],
            "region": "eu-central-1" if i % 3 else "us-east-1",
            "trace_id": f"tr-{100000 + (i // 4):06d}",
        }
        lines.append(json.dumps(rec, separators=(",", ":")))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _gen_telemetry_csv(n_rows: int = 2500) -> bytes:
    rows = ["timestamp_ms,device_id,temp_c,humidity_pct,pressure_hpa,battery_mv,status"]
    for i in range(n_rows):
        ts = 1796160000000 + i * 250
        dev = f"sensor-node-{i % 16:02d}"
        temp = 21.5 + math.sin(i * 0.05) * 3.0
        hum = 45.0 + math.cos(i * 0.03) * 5.0
        pres = 1013.2 + math.sin(i * 0.01) * 1.5
        bat = 4180 - (i // 20)
        st = "OK" if i % 40 else "CALIBRATING"
        rows.append(f"{ts},{dev},{temp:.2f},{hum:.2f},{pres:.2f},{bat},{st}")
    return ("\n".join(rows) + "\n").encode("utf-8")


def _gen_numeric_waveform(n_samples: int = 35000) -> bytes:
    buf = bytearray()
    for i in range(n_samples):
        val = int(
            math.sin(i * 0.02) * 100000 + math.cos(i * 0.007) * 50000 + (i % 17) * 3
        )
        buf.extend(struct.pack("<i", val))
    return bytes(buf)


def _gen_nested_gzip_stream() -> bytes:
    inner = _gen_ndjson_logs(900)
    return gzip.compress(inner, compresslevel=6)


def _gen_random_noise(size: int = 65536) -> bytes:
    # Deterministic high-entropy pseudo-random bytes
    import hashlib

    out = bytearray()
    seed = b"blackhole-entropy-test"
    while len(out) < size:
        seed = hashlib.sha256(seed).digest()
        out.extend(seed)
    return bytes(out[:size])


def _zstd_compress(data: bytes) -> bytes | None:
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        return None
    proc = subprocess.run(
        [zstd_bin, "-19", "-q", "-c"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return proc.stdout


def run_benchmarks() -> List[Dict]:
    """Run all benchmarks and return structured comparison results."""
    datasets: List[Tuple[str, bytes]] = [
        ("NDJSON Logs", _gen_ndjson_logs()),
        ("Telemetry CSV", _gen_telemetry_csv()),
        ("Int32 Waveform", _gen_numeric_waveform()),
        ("Nested .gz Stream", _gen_nested_gzip_stream()),
        ("Random Noise (64K)", _gen_random_noise()),
    ]

    has_zstd = shutil.which("zstd") is not None
    results = []

    for name, data in datasets:
        row: Dict = {"dataset": name, "orig_bytes": len(data), "entries": {}}
        competitors: List[Tuple[str, Callable[[bytes], bytes | None]]] = [
            ("gzip-9", lambda d: gzip.compress(d, compresslevel=9)),
            ("bzip2-9", lambda d: bz2.compress(d, compresslevel=9)),
            (
                "lzma-9e",
                lambda d: lzma.compress(
                    d, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME
                ),
            ),
        ]
        if has_zstd:
            competitors.append(("zstd-19", _zstd_compress))
        competitors.extend(
            [
                ("bh-cmix", lambda d: compress_bytes(d, mode="cmix")),
                ("bh-predict", lambda d: compress_bytes(d, mode="predict")),
                ("bh-balanced", lambda d: compress_bytes(d, mode="balanced")),
                ("bh-singularity", lambda d: compress_bytes(d, mode="singularity")),
            ]
        )

        for label, fn in competitors:
            t0 = time.perf_counter()
            out = fn(data)
            dt = time.perf_counter() - t0
            if out is None:
                continue
            extra = ""
            if label.startswith("bh-"):
                assert decompress_bytes(out) == data
                st = inspect_archive(out)
                extra = "+".join(sorted(st.pipelines.keys()))
            row["entries"][label] = {
                "bytes": len(out),
                "ratio": len(data) / len(out) if out else 1.0,
                "ms": dt * 1000.0,
                "pipeline": extra,
            }
        results.append(row)
    return results


def format_benchmark_report(results: List[Dict]) -> str:
    """Format benchmark results into a readable ASCII/Markdown table."""
    lines = [f"BlackHole Benchmark (C99 kernel active: {has_c_kernel()})", ""]
    for row in results:
        lines.append(f"=== {row['dataset']} ({row['orig_bytes']:,} bytes) ===")
        entries = sorted(row["entries"].items(), key=lambda kv: kv[1]["bytes"])
        for label, info in entries:
            pipe = f"  [{info['pipeline']}]" if info["pipeline"] else ""
            lines.append(
                f"  {label:<15} {info['bytes']:>9,} B  ({info['ratio']:>6.2f}x)  {info['ms']:>7.1f} ms{pipe}"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_benchmark_report(run_benchmarks()))
