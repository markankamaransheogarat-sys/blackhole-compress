"""Pied Piper & Universal Compression Theories Benchmark Arena.

Compares every major paradigm of compression theory on identical datasets,
computing compression ratio, throughput, and the Silicon Valley Weissman Score:

    W = alpha * (r / r_base) * (log(T_base) / log(T))

Theories benchmarked:
  1. Pied Piper Middle-Out (CDF 5/3 Integer Lifting Wavelet) + CMIX / LZMA2
  2. Pied Piper Global Grammar (RePair Context-Free Grammar) + CMIX / LZMA2
  3. Kolmogorov Predictive Residual (AR(2) Newton-2 & 1st-Order Delta)
  4. Block-Sorting Theory (BWT + MTF + Bijective RLE0 + CMIX)
  5. Neural / Bayesian Probability Mixing (PAQ-Style BH-CMIX)
  6. Dictionary / Markov LZ (Deflate/Gzip-9, Zstd-19, LZMA2-9e)
  7. Shannon Rate-Distortion R(D) Lossy Quantized Middle-Out Wavelet (with SNR dB)
"""

from __future__ import annotations

import bz2
import gzip
import json
import lzma
import math
import shutil
import struct
import subprocess
import time
from typing import Callable, Dict, List, Tuple

from blackhole.archive import compress_bytes, decompress_bytes, inspect_archive
from blackhole.cmix import cmix_compress, cmix_decompress
from blackhole.transforms import (
    bwt_mtf_forward,
    bwt_mtf_inverse,
    grammar_forward,
    grammar_inverse,
    midout_encode_ws,
    midout_inverse,
    pred2_forward,
    pred2_inverse,
    shannon_entropy,
)


def weissman_score(
    ratio: float,
    time_s: float,
    base_ratio: float,
    base_time_s: float,
    alpha: float = 1.0,
) -> float:
    """Compute Silicon Valley Weissman Score relative to gzip-9 baseline."""
    t_cur = max(time_s, 1e-4)
    t_base = max(base_time_s, 1e-4)
    # Clamp log denominator safely for sub-millisecond runs
    log_cur = math.log(max(t_cur * 1000.0 + 1.1, 1.1))
    log_base = math.log(max(t_base * 1000.0 + 1.1, 1.1))
    return alpha * (ratio / max(base_ratio, 1e-9)) * (log_base / log_cur)


def _zstd19(data: bytes) -> bytes | None:
    z = shutil.which("zstd")
    if not z:
        return None
    return subprocess.run(
        [z, "-19", "-q", "-c"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    ).stdout


def _gen_audio_pcm16(n_samples: int = 32768) -> bytes:
    """Smooth multi-harmonic 16-bit audio-like waveform + micro-noise."""
    out = bytearray(n_samples * 2)
    for i in range(n_samples):
        val = int(
            18000 * math.sin(i * 0.035)
            + 7000 * math.sin(i * 0.11)
            + 2500 * math.cos(i * 0.007)
            + ((i * 17) % 11)
            - 5
        )
        struct.pack_into("<h", out, i * 2, max(-32768, min(32767, val)))
    return bytes(out)


def _gen_source_code_corpus() -> bytes:
    """Realistic structured source code / AST-like text with long-range repeats."""
    blocks = []
    for i in range(250):
        blocks.append(
            f"function computeNode_{i % 25}(state, delta, weight) {{\n"
            f"  const acc = (state.energy * 0.992) + (delta * weight);\n"
            f"  if (acc > {100 + (i % 7) * 10}) return {{ ok: true, id: 'n-{i % 15}', val: acc }};\n"
            f"  return {{ ok: false, id: 'n-{i % 15}', val: 0 }};\n"
            f"}}\n"
        )
    return "".join(blocks).encode("utf-8")


def _gen_ndjson_telemetry() -> bytes:
    lines = []
    for i in range(800):
        lines.append(
            json.dumps(
                {
                    "ts": 1796200000 + i * 5,
                    "pod": f"quant-engine-{i % 6}",
                    "cpu": round(0.15 + (i % 19) * 0.02, 3),
                    "mem_mb": 512 + (i % 8) * 16,
                    "status": "OK" if i % 13 else "DEGRADED",
                },
                separators=(",", ":"),
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _lossy_middle_out_wavelet_test(
    pcm_bytes: bytes, q_step: int = 32
) -> Tuple[bytes, float]:
    """Rate-Distortion R(D) experiment: Middle-Out CDF 5/3 + Dead-Zone Quantization + LZMA2."""
    n = len(pcm_bytes) // 2
    orig = list(struct.unpack(f"<{n}h", pcm_bytes))
    # Run 4-level CDF 5/3 forward on unsigned 16-bit view
    enc = midout_encode_ws(pcm_bytes, ws=2, max_levels=4)
    header = enc[:4]
    # Header sizes: ws(1), levels(1), uvarint(n), uvarint(tail_len)
    from blackhole.transforms import decode_uvarint

    n_words, off = decode_uvarint(enc, 2)
    tail_len, off = decode_uvarint(enc, off)
    hdr_prefix = enc[:off]
    coeffs = list(struct.unpack_from(f"<{n_words}h", enc, off))

    # Quantize high-frequency detail bands (keep coarse lowpass band exact!)
    coarse_len = n_words
    for _ in range(enc[1]):
        coarse_len = (coarse_len + 1) // 2

    q_coeffs = coeffs[:]
    for i in range(coarse_len, n_words):
        v = q_coeffs[i]
        q_coeffs[i] = int(round(v / q_step)) * q_step

    quant_payload = hdr_prefix + struct.pack(f"<{n_words}h", *q_coeffs)
    comp = lzma.compress(
        quant_payload, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME
    )

    # Reconstruct lossy signal & measure SNR (dB)
    rec_bytes = midout_inverse(quant_payload)
    rec = list(struct.unpack(f"<{n}h", rec_bytes))
    sig_pow = sum(x * x for x in orig)
    err_pow = sum((a - b) * (a - b) for a, b in zip(orig, rec))
    snr_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-9))
    return comp, snr_db


def run_arena() -> None:
    corpora: List[Tuple[str, bytes]] = [
        ("16-bit Harmonic Audio/Signal", _gen_audio_pcm16()),
        ("Long-Range Source Code", _gen_source_code_corpus()),
        ("NDJSON Telemetry", _gen_ndjson_telemetry()),
    ]

    for title, data in corpora:
        print(
            f"\n==================== {title} ({len(data):,} B, H0={shannon_entropy(data):.2f} b/B) ===================="
        )
        t0 = time.perf_counter()
        gz = gzip.compress(data, 9)
        t_gz = time.perf_counter() - t0
        r_gz = len(data) / len(gz)

        methods: List[Tuple[str, Callable[[bytes], bytes]]] = [
            ("Gzip-9 (LZ77+Huffman)", lambda d: gzip.compress(d, 9)),
            ("Zstd-19 (LZ77+FSE)", lambda d: _zstd19(d) or d),
            ("Bzip2-9 (BWT+Huffman)", lambda d: bz2.compress(d, 9)),
            (
                "LZMA2-9e (LZ77+Markov)",
                lambda d: lzma.compress(d, preset=9 | lzma.PRESET_EXTREME),
            ),
            ("PAQ Context-Mixer (BH-CMIX)", lambda d: cmix_compress(d)),
            (
                "Pied Piper Middle-Out (W5/3+CMIX)",
                lambda d: cmix_compress(
                    midout_encode_ws(d, ws=2 if len(d) % 2 == 0 else 1)
                ),
            ),
            (
                "Pied Piper Middle-Out (W5/3+LZMA2)",
                lambda d: lzma.compress(
                    midout_encode_ws(d, ws=2 if len(d) % 2 == 0 else 1),
                    preset=9 | lzma.PRESET_EXTREME,
                ),
            ),
            (
                "Pied Piper Grammar (RePair+LZMA2)",
                lambda d: lzma.compress(
                    grammar_forward(d) or d, preset=9 | lzma.PRESET_EXTREME
                ),
            ),
            (
                "Block-Sort + CMIX (BWT+MTF+CMIX)",
                lambda d: cmix_compress(bwt_mtf_forward(d)),
            ),
            (
                "BlackHole Singularity (Auto-Race)",
                lambda d: compress_bytes(d, mode="singularity"),
            ),
        ]

        rows = []
        for label, fn in methods:
            ts = time.perf_counter()
            out = fn(data)
            dt = time.perf_counter() - ts
            ratio = len(data) / len(out)
            w = weissman_score(ratio, dt, r_gz, t_gz)
            rows.append((len(out), ratio, dt * 1000.0, w, label))

        rows.sort(key=lambda r: r[0])
        for size_b, ratio, ms, w, label in rows:
            extra = ""
            if "BlackHole" in label:
                st = inspect_archive(compress_bytes(data, mode="singularity"))
                extra = f" [{'+'.join(st.pipelines.keys())}]"
            print(
                f"  {label:<36} {size_b:>8,} B  ({ratio:>6.2f}x)  {ms:>7.1f} ms  Weissman={w:>5.2f}{extra}"
            )

        if "Audio" in title:
            for q in (16, 64, 256):
                lossy_out, snr = _lossy_middle_out_wavelet_test(data, q_step=q)
                print(
                    f"  [Rate-Distortion Lossy q={q:<3}]      {len(lossy_out):>8,} B  ({len(data) / len(lossy_out):>6.2f}x)  SNR={snr:>5.1f} dB"
                )


if __name__ == "__main__":
    run_arena()
