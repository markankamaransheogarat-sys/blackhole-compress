# BlackHole (`blackhole-compress`)

**BlackHole** is a multi-stage adaptive lossless compression engine designed to squeeze structured, binary, numeric, multi-file, and already-compressed container payloads far beyond traditional single-pass compressors (`gzip`, `bzip2`, `zstd`, `xz/lzma`).

Every compressed `.bh` archive is **100% bit-exact**, verified by **SHA-256** on decompression, and automatically falls back to `STORE` on incompressible high-entropy data so it never suffers compression bloat.

---

## Architecture

```mermaid
flowchart LR
    In["Input File / Directory"] --> Sort["Type-Aware Solid File Sorter"]
    Sort --> CDC["FastCDC Gear-Hash Chunker + SHA-256 Dedup"]
    CDC --> Transforms["Invertible Transforms: RAW | DELT | COLM | BWT+MTF+RLE0 | BCJ | DICT | REPACK"]
    Transforms --> Race["Strategy Racing Engine: BH-CMIX | LZMA2 | BZ2 | ZLIB | STORE"]
    Race --> Archive[".bh Binary Archive + SHA-256"]
```

### Why It Compresses Harder
1. **FastCDC Global Deduplication (`chunker.py`)**: Content-defined Gear-hash chunking collapses identical blocks across files and offsets into tiny chunk references.
2. **Type-Aware Solid Archiving (`archive.py`)**: Groups files by type (`.json`, `.csv`, `.log`, source code, containers) before chunking so cross-file context stays hot.
3. **Deep Container Unpacking (`REPACK`)**: Detects `.gz` and `.zip` deflate streams, verifies bit-exact zlib reconstruction (`levels 1..9`), unpacks the raw payload, applies columnar/delta pre-conditioning, and compresses everything in one unified stream — restoring the exact original `.gz`/`.zip` byte-for-byte.
4. **Invertible Structural Pre-Conditioning (`transforms.py`)**:
   - `COLM`: Lossless record-columnar transposer for CSV, TSV, logs, and NDJSON (zero framing overhead per field).
   - `DELT`: Multi-stride (`1, 2, 4, 8`) bytewise subtraction/XOR delta selector for numeric arrays, telemetry, and waveforms.
   - `BWT+MTF+RLE0`: `O(n log n)` suffix-array Burrows–Wheeler Transform + Move-To-Front + bijective base-2 zero-run encoding.
   - `BCJ`: Bijective x86/x86-64 `E8`/`E9` relative-to-absolute call/jump filter.
   - `DICT`: Frequent multi-byte token dictionary substitution.
5. **Custom PAQ-Style Context-Mixing Kernel (`csrc/bh_cmix.c` + `cmix.py`)**:
   - 8 statistical bit-level models (Order-0, 1, 2, 3, 4, 6, Word-Hash, Sparse/Columnar) + 4 MB sliding-window Exact Match Model.
   - Context-indexed Logistic Neural Mixer (`stretch -> weighted sum -> squash`) + Secondary Symbol Estimation (SSE) + exact 32-bit binary arithmetic coder.
   - Auto-compiles to native C99 (`gcc -O3`) when available and ships with a bit-compatible pure-Python fallback.

> **Information-Theory Note:** By the Pigeonhole Principle and Shannon's source coding theorem, no lossless algorithm can shrink arbitrary random or encrypted noise. BlackHole detects high-entropy blocks and bypasses them via `STORE` with minimal framing overhead.

---

## Benchmark Results

Measured with `bh bench` (`C99 kernel active: True`):

| Dataset | Raw Size | `gzip -9` | `zstd -19` | `bzip2 -9` | `lzma -9e` | **BlackHole (`singularity`)** | Winning Pipeline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **NDJSON Logs** | 207,385 B | 12,836 B (16.16x) | 11,025 B (18.81x) | 7,722 B (26.86x) | 9,640 B (21.51x) | **3,186 B (65.09x)** | `COLM+LZMA2` |
| **Telemetry CSV** | 143,141 B | 25,504 B (5.61x) | 13,576 B (10.54x) | 16,957 B (8.44x) | 12,052 B (11.88x) | **5,074 B (28.21x)** | `COLM+LZMA2` |
| **Int32 Waveform** | 140,000 B | 101,330 B (1.38x) | 90,912 B (1.54x) | 85,393 B (1.64x) | 72,780 B (1.92x) | **14,057 B (9.96x)** | `PRED2+BZ2` |
| **Nested `.gz` Stream** | 10,880 B | 9,963 B (1.09x) | 9,864 B (1.10x) | 10,121 B (1.07x) | 9,868 B (1.10x) | **2,652 B (4.10x)** | `REPACK+LZMA2` |
| **Random Noise (64K)** | 65,536 B | 65,574 B (1.00x) | 65,549 B (1.00x) | 66,196 B (0.99x) | 65,600 B (1.00x) | **65,667 B (1.00x)** | `STORE` |

---

## Quickstart

### Install
```bash
git clone https://github.com/markankamaransheogarat-sys/blackhole-compress.git
cd blackhole-compress
pip install -e .
```

### CLI Usage
```bash
# Maximum compression ("singularity" mode) on a file or directory
bh compress logs.ndjson -o logs.ndjson.bh --mode singularity

# Pure custom Context-Mixing neural-style bit predictor
bh compress README.md -o README.bh --mode cmix

# Inspect chunk stats, deduplication savings, and winning pipelines
bh inspect logs.ndjson.bh

# Decompress and verify SHA-256
bh decompress logs.ndjson.bh -o logs.restored.ndjson

# Run live benchmark vs gzip, bzip2, zstd, lzma
bh bench
```

### Python API
```python
from blackhole import compress_bytes, decompress_bytes

data = b'{"ts":"2026-12-01","ok":true}\n' * 500
packed = compress_bytes(data, mode="singularity")
assert decompress_bytes(packed) == data
```

### Tests
```bash
pytest -v
```

---

## Mobile App (PWA) & Server Boost (`bh serve`)

BlackHole includes an offline-capable **Progressive Web App** in `docs/` that runs the bit-compatible `BH01` engine (`FastCDC`, `COLM`, `DELT`, `BWT+MTF+RLE0`, `BCJ`, `BH-CMIX`, and browser `Deflate`) inside a Web Worker directly on iOS / Android:

* **GitHub Pages (Phone Browser / Add to Home Screen):**  
  `https://markankamaransheogarat-sys.github.io/blackhole-compress/`
* **Android APK (Native ARM64 C99 NDK + Offline UI):**  
  Download `BlackHole-v0.1.0-android.apk` directly from [GitHub Releases (`android-latest`)](https://github.com/markankamaransheogarat-sys/blackhole-compress/releases/tag/android-latest).
* **Local Hybrid Mode (`bh serve`):**  
  Run `bh serve --host 0.0.0.0 --port 8787` on your machine and open `http://<your-ip>:8787` on your phone — the UI auto-detects `/api/health` and unlocks **Server C99 + LZMA2-Extreme Boost**.
