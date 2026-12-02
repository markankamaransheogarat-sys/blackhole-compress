"""Invertible pre-conditioning transforms for the BlackHole compression engine.

Every transform is strictly bijective (100% bit-exact roundtrip) and prefixes
its output with a compact self-describing header when applied.
"""

from __future__ import annotations

import math
import struct
import zlib
from collections import Counter
from typing import List, Tuple

from .cmix import bwt_forward, bwt_inverse, prank_forward, prank_inverse
from .errors import CorruptedArchiveError, UnsupportedFeatureError

TRANSFORM_RAW = 0
TRANSFORM_DELTA = 1
TRANSFORM_BWT = 2
TRANSFORM_COLUMNAR = 3
TRANSFORM_BCJ = 4
TRANSFORM_DICT = 5
TRANSFORM_REPACK = 6
TRANSFORM_PRED2 = 7
TRANSFORM_MIDOUT = 8
TRANSFORM_GRAMMAR = 9
TRANSFORM_PRANK = 10

TRANSFORM_NAMES = {
    TRANSFORM_RAW: "RAW",
    TRANSFORM_DELTA: "DELT",
    TRANSFORM_BWT: "BWT+MTF+RLE0",
    TRANSFORM_COLUMNAR: "COLM",
    TRANSFORM_BCJ: "BCJ-x86",
    TRANSFORM_DICT: "DICT",
    TRANSFORM_REPACK: "REPACK",
    TRANSFORM_PRED2: "PRED2",
    TRANSFORM_MIDOUT: "MIDOUT-W53",
    TRANSFORM_GRAMMAR: "REPAIR-CFG",
    TRANSFORM_PRANK: "PRANK-AI",
}

_BWT_CHUNK_SIZE = 256 * 1024


def encode_uvarint(n: int) -> bytes:
    """Encode a non-negative integer as an unsigned LEB128 varint."""
    if n < 0:
        raise ValueError("varint must be non-negative")
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def decode_uvarint(buf: bytes | memoryview, offset: int) -> Tuple[int, int]:
    """Decode an unsigned LEB128 varint starting at `offset`."""
    shift = 0
    result = 0
    n = len(buf)
    while offset < n:
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, offset
        shift += 7
        if shift > 63:
            raise CorruptedArchiveError("Varint overflow")
    raise CorruptedArchiveError("Truncated varint")


def shannon_entropy(data: bytes) -> float:
    """Compute zero-order Shannon entropy in bits per byte [0.0, 8.0]."""
    n = len(data)
    if n == 0:
        return 0.0
    counts = Counter(data)
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        ent -= p * math.log2(p)
    return ent


# ---------------------------------------------------------------------------
# 1. Multi-Stride Delta Transform (DELT)
# ---------------------------------------------------------------------------


def delta_forward(data: bytes, stride: int = 1, xor_mode: bool = False) -> bytes:
    """Apply invertible stride-k bytewise subtraction or XOR delta."""
    n = len(data)
    if n == 0:
        return bytes([stride, int(xor_mode)])
    out = bytearray(2 + n)
    out[0] = stride
    out[1] = 1 if xor_mode else 0
    out[2 : 2 + stride] = data[:stride]
    if xor_mode:
        for i in range(stride, n):
            out[2 + i] = data[i] ^ data[i - stride]
    else:
        for i in range(stride, n):
            out[2 + i] = (data[i] - data[i - stride]) & 0xFF
    return bytes(out)


def delta_inverse(payload: bytes) -> bytes:
    """Invert stride-k delta transform."""
    if len(payload) < 2:
        raise CorruptedArchiveError("Truncated DELTA payload")
    stride = payload[0]
    xor_mode = bool(payload[1])
    if stride == 0 or stride > 32:
        raise CorruptedArchiveError(f"Invalid DELTA stride: {stride}")
    n = len(payload) - 2
    if n == 0:
        return b""
    out = bytearray(n)
    init = min(stride, n)
    out[:init] = payload[2 : 2 + init]
    if xor_mode:
        for i in range(stride, n):
            out[i] = payload[2 + i] ^ out[i - stride]
    else:
        for i in range(stride, n):
            out[i] = (out[i - stride] + payload[2 + i]) & 0xFF
    return bytes(out)


def best_delta_candidate(data: bytes) -> bytes | None:
    """Test strides {1, 2, 4, 8} on a sample and return lowest-entropy delta stream."""
    if len(data) < 64:
        return None
    sample = data[: min(len(data), 16384)]
    base_ent = shannon_entropy(sample)
    best_score = base_ent - 0.15
    best_cfg: Tuple[int, bool] | None = None
    for stride in (1, 2, 4, 8):
        if len(sample) <= stride * 2:
            continue
        for xor_mode in (False, True):
            cand = delta_forward(sample, stride=stride, xor_mode=xor_mode)[2:]
            ent = shannon_entropy(cand)
            if ent < best_score:
                best_score = ent
                best_cfg = (stride, xor_mode)
    if best_cfg is None:
        return None
    return delta_forward(data, stride=best_cfg[0], xor_mode=best_cfg[1])


# ---------------------------------------------------------------------------
# 2. Burrows-Wheeler + Move-To-Front + Bijective RLE0 (BWT)
# ---------------------------------------------------------------------------


def _mtf_rle0_forward(data: bytes) -> bytes:
    table = list(range(256))
    out = bytearray()
    zero_run = 0

    def flush_zeros() -> None:
        nonlocal zero_run
        k = zero_run
        while k > 0:
            k -= 1
            out.append(k & 1)
            k >>= 1
        zero_run = 0

    for byte in data:
        idx = table.index(byte)
        if idx != 0:
            table.pop(idx)
            table.insert(0, byte)
        if idx == 0:
            zero_run += 1
        else:
            if zero_run:
                flush_zeros()
            if idx < 254:
                out.append(idx + 1)
            else:
                out.append(255)
                out.append(idx - 254)
    if zero_run:
        flush_zeros()
    return bytes(out)


def _mtf_rle0_inverse(data: bytes, expected_len: int) -> bytes:
    table = list(range(256))
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b <= 1:
            run = 0
            weight = 1
            while i < n and data[i] <= 1:
                run += (data[i] + 1) * weight
                weight <<= 1
                i += 1
            val = table[0]
            out.extend([val] * run)
            continue
        if b < 255:
            idx = b - 1
            i += 1
        else:
            if i + 1 >= n:
                raise CorruptedArchiveError("Truncated MTF escape sequence")
            idx = 254 + data[i + 1]
            if idx > 255:
                raise CorruptedArchiveError("Invalid MTF index")
            i += 2
        val = table.pop(idx)
        table.insert(0, val)
        out.append(val)
    if len(out) != expected_len:
        raise CorruptedArchiveError(
            f"MTF decoded length mismatch: {len(out)} != {expected_len}"
        )
    return bytes(out)


def bwt_mtf_forward(data: bytes, chunk_size: int = _BWT_CHUNK_SIZE) -> bytes:
    """Apply chunked BWT + Move-To-Front + bijective RLE0."""
    n = len(data)
    out = bytearray(encode_uvarint(n))
    pos = 0
    while pos < n:
        block = data[pos : pos + chunk_size]
        bwt_bytes, prim = bwt_forward(block)
        rle_bytes = _mtf_rle0_forward(bwt_bytes)
        out.extend(encode_uvarint(len(block)))
        out.extend(encode_uvarint(prim))
        out.extend(encode_uvarint(len(rle_bytes)))
        out.extend(rle_bytes)
        pos += len(block)
    return bytes(out)


def bwt_mtf_inverse(payload: bytes) -> bytes:
    """Invert chunked BWT + MTF + RLE0."""
    orig_len, off = decode_uvarint(payload, 0)
    out = bytearray()
    while len(out) < orig_len:
        blk_len, off = decode_uvarint(payload, off)
        prim, off = decode_uvarint(payload, off)
        rle_len, off = decode_uvarint(payload, off)
        if off + rle_len > len(payload):
            raise CorruptedArchiveError("Truncated BWT block")
        rle_bytes = payload[off : off + rle_len]
        off += rle_len
        bwt_bytes = _mtf_rle0_inverse(rle_bytes, blk_len)
        out.extend(bwt_inverse(bwt_bytes, prim))
    if len(out) != orig_len or off != len(payload):
        raise CorruptedArchiveError("BWT payload trailing or length mismatch")
    return bytes(out)


# ---------------------------------------------------------------------------
# 3. Lossless Record-Columnar Transposer (COLM)
# ---------------------------------------------------------------------------


def columnar_forward(data: bytes, delim: int | None = None) -> bytes | None:
    """Transpose delimited records (CSV, TSV, logs, NDJSON) into column-major order.

    Guaranteed 100% bit-exact because neither newline (0x0A) nor `delim` can
    appear inside any split field, enabling zero-overhead joining.
    """
    if len(data) < 256 or b"\n" not in data:
        return None
    lines = data.split(b"\n")
    if len(lines) < 8:
        return None

    if delim is None:
        sample_lines = lines[: min(len(lines), 64)]
        best_delim = None
        best_score = 0.0
        for cand in (ord(","), ord("\t"), ord("|"), ord('"'), ord(" "), ord(";")):
            counts = [ln.count(cand) + 1 for ln in sample_lines if ln]
            if not counts:
                continue
            avg = sum(counts) / len(counts)
            if avg < 2.5:
                continue
            mode_cnt = Counter(counts).most_common(1)[0][1]
            consistency = mode_cnt / len(counts)
            score = consistency * min(avg, 32.0)
            if consistency >= 0.45 and score > best_score:
                best_score = score
                best_delim = cand
        if best_delim is None:
            return None
        delim = best_delim

    if delim == 10:
        return None

    delim_b = bytes([delim])
    rows = [ln.split(delim_b) for ln in lines]
    col_counts = [len(r) for r in rows]
    max_cols = max(col_counts)
    if max_cols < 2:
        return None

    # RLE-encode col_counts: pairs of (count, repeat)
    rle_counts = bytearray()
    cur_val = col_counts[0]
    run = 1
    runs: List[Tuple[int, int]] = []
    for v in col_counts[1:]:
        if v == cur_val:
            run += 1
        else:
            runs.append((cur_val, run))
            cur_val = v
            run = 1
    runs.append((cur_val, run))
    rle_counts.extend(encode_uvarint(len(runs)))
    for val, rep in runs:
        rle_counts.extend(encode_uvarint(val))
        rle_counts.extend(encode_uvarint(rep))

    out = bytearray()
    out.append(delim)
    out.extend(encode_uvarint(len(rows)))
    out.extend(encode_uvarint(max_cols))
    out.extend(rle_counts)

    for c in range(max_cols):
        col_fields = [r[c] for r in rows if len(r) > c]
        out.extend(b"\n".join(col_fields))
        if c + 1 < max_cols:
            out.append(10)

    return bytes(out)


def columnar_inverse(payload: bytes) -> bytes:
    """Invert COLM columnar transposition back to exact original bytes."""
    if len(payload) < 4:
        raise CorruptedArchiveError("Truncated COLM payload")
    delim = payload[0]
    delim_b = bytes([delim])
    n_rows, off = decode_uvarint(payload, 1)
    max_cols, off = decode_uvarint(payload, off)
    n_runs, off = decode_uvarint(payload, off)

    col_counts: List[int] = []
    for _ in range(n_runs):
        val, off = decode_uvarint(payload, off)
        rep, off = decode_uvarint(payload, off)
        col_counts.extend([val] * rep)
    if len(col_counts) != n_rows:
        raise CorruptedArchiveError("COLM row count mismatch")

    total_fields = sum(col_counts)
    fields = payload[off:].split(b"\n")
    if len(fields) != total_fields:
        raise CorruptedArchiveError(
            f"COLM field count mismatch: {len(fields)} != {total_fields}"
        )

    rows: List[List[bytes]] = [[] for _ in range(n_rows)]
    f_idx = 0
    for c in range(max_cols):
        for r_idx in range(n_rows):
            if col_counts[r_idx] > c:
                rows[r_idx].append(fields[f_idx])
                f_idx += 1

    return b"\n".join(delim_b.join(r) for r in rows)


# ---------------------------------------------------------------------------
# 4. Bijective x86/x86-64 Call/Jump Filter (BCJ)
# ---------------------------------------------------------------------------


def bcj_forward(data: bytes) -> bytes:
    """Convert x86 relative E8/E9 32-bit offsets to absolute addresses (100% bijective)."""
    n = len(data)
    if n < 5:
        return data
    buf = bytearray(data)
    i = 0
    limit = n - 5
    while i <= limit:
        op = buf[i]
        if op == 0xE8 or op == 0xE9:
            val = struct.unpack_from("<I", buf, i + 1)[0]
            struct.pack_into("<I", buf, i + 1, (val + i + 5) & 0xFFFFFFFF)
            i += 5
        else:
            i += 1
    return bytes(buf)


def bcj_inverse(data: bytes) -> bytes:
    """Invert bijective x86 E8/E9 filter."""
    n = len(data)
    if n < 5:
        return data
    buf = bytearray(data)
    i = 0
    limit = n - 5
    while i <= limit:
        op = buf[i]
        if op == 0xE8 or op == 0xE9:
            val = struct.unpack_from("<I", buf, i + 1)[0]
            struct.pack_into("<I", buf, i + 1, (val - i - 5) & 0xFFFFFFFF)
            i += 5
        else:
            i += 1
    return bytes(buf)


# ---------------------------------------------------------------------------
# 5. Frequent Multi-Byte Token Dictionary Substitutor (DICT)
# ---------------------------------------------------------------------------


def dict_forward(data: bytes) -> bytes | None:
    """Replace high-frequency repeating tokens (len 6..24) with 2-byte codes."""
    n = len(data)
    if n < 512:
        return None
    counts = Counter(data)
    # Choose the rarest byte as escape sentinel
    esc = min(range(256), key=lambda b: counts.get(b, 0))

    # Extract candidate 6..24 byte slices around common delimiters/prefixes
    sample = data[: min(n, 131072)]
    cand_counts: Counter[bytes] = Counter()
    for step_len in (8, 12, 16):
        for i in range(0, len(sample) - step_len, 3):
            tok = sample[i : i + step_len]
            if esc not in tok:
                cand_counts[tok] += 1

    # Select top non-overlapping tokens with strong net savings
    tokens: List[bytes] = []
    for tok, freq in cand_counts.most_common(400):
        if freq < 6:
            break
        if any(tok in existing or existing in tok for existing in tokens):
            continue
        if (len(tok) - 2) * freq > len(tok) + 16:
            tokens.append(tok)
            if len(tokens) == 254:
                break

    if not tokens:
        return None

    # Apply fast greedy replacement
    out = bytearray()
    out.append(esc)
    out.extend(encode_uvarint(len(tokens)))
    for tok in tokens:
        out.append(len(tok))
        out.extend(tok)

    # Build lookup by first 2 bytes for fast scan
    by_prefix: dict[bytes, List[Tuple[int, bytes]]] = {}
    for tid, tok in enumerate(tokens):
        by_prefix.setdefault(tok[:2], []).append((tid, tok))
    for lst in by_prefix.values():
        lst.sort(key=lambda x: len(x[1]), reverse=True)

    i = 0
    while i < n:
        if i + 2 <= n:
            cands = by_prefix.get(data[i : i + 2])
            if cands:
                matched = False
                for tid, tok in cands:
                    tlen = len(tok)
                    if data[i : i + tlen] == tok:
                        out.append(esc)
                        out.append(tid)
                        i += tlen
                        matched = True
                        break
                if matched:
                    continue
        b = data[i]
        if b == esc:
            out.append(esc)
            out.append(255)
        else:
            out.append(b)
        i += 1

    if len(out) >= int(n * 0.94):
        return None
    return bytes(out)


def dict_inverse(payload: bytes) -> bytes:
    """Invert DICT token substitution."""
    if len(payload) < 2:
        raise CorruptedArchiveError("Truncated DICT payload")
    esc = payload[0]
    n_tok, off = decode_uvarint(payload, 1)
    if n_tok > 254:
        raise CorruptedArchiveError("Invalid DICT token count")
    tokens: List[bytes] = []
    for _ in range(n_tok):
        if off >= len(payload):
            raise CorruptedArchiveError("Truncated DICT table")
        tlen = payload[off]
        off += 1
        if off + tlen > len(payload):
            raise CorruptedArchiveError("Truncated DICT token")
        tokens.append(payload[off : off + tlen])
        off += tlen

    out = bytearray()
    n = len(payload)
    while off < n:
        b = payload[off]
        off += 1
        if b == esc:
            if off >= n:
                raise CorruptedArchiveError("Truncated DICT escape")
            code = payload[off]
            off += 1
            if code == 255:
                out.append(esc)
            elif code < n_tok:
                out.extend(tokens[code])
            else:
                raise CorruptedArchiveError("Invalid DICT token ID")
        else:
            out.append(b)
    return bytes(out)


# ---------------------------------------------------------------------------
# 6. Bit-Exact Deep Container Unpacker (REPACK: GZIP & ZIP Deflate Streams)
# ---------------------------------------------------------------------------


def _find_matching_zlib_level(raw: bytes, target_deflate: bytes) -> int | None:
    for level in (6, 9, 1, 5, 4, 7, 8, 2, 3):
        comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=-15)
        repacked = comp.compress(raw) + comp.flush()
        if repacked == target_deflate:
            return level
    return None


def _repack_gzip(data: bytes) -> bytes | None:
    if len(data) < 18 or data[:3] != b"\x1f\x8b\x08":
        return None
    flg = data[3]
    if flg & 0xE0:
        return None
    off = 10
    n = len(data)
    try:
        if flg & 0x04:  # FEXTRA
            if off + 2 > n:
                return None
            xlen = struct.unpack_from("<H", data, off)[0]
            off += 2 + xlen
        if flg & 0x08:  # FNAME
            end = data.index(0, off)
            off = end + 1
        if flg & 0x10:  # FCOMMENT
            end = data.index(0, off)
            off = end + 1
        if flg & 0x02:  # FHCRC
            off += 2
    except ValueError:
        return None
    if off + 8 >= n:
        return None

    header = data[:off]
    deflate_stream = data[off:-8]
    trailer = data[-8:]
    try:
        dec = zlib.decompressobj(wbits=-15)
        raw = dec.decompress(deflate_stream) + dec.flush()
        if dec.unused_data:
            return None
    except zlib.error:
        return None

    level = _find_matching_zlib_level(raw, deflate_stream)
    if level is None:
        return None

    inner_tid = TRANSFORM_RAW
    inner_payload = raw
    colm = columnar_forward(raw)
    if colm is not None:
        inner_tid = TRANSFORM_COLUMNAR
        inner_payload = colm
    else:
        delt = best_delta_candidate(raw)
        if delt is not None:
            inner_tid = TRANSFORM_DELTA
            inner_payload = delt

    out = bytearray([1, level])
    out.extend(encode_uvarint(len(header)))
    out.extend(header)
    out.extend(trailer)
    out.append(inner_tid)
    out.extend(inner_payload)
    return bytes(out)


def _repack_zip(data: bytes) -> bytes | None:
    if len(data) < 30 or data[:4] != b"PK\x03\x04":
        return None
    # Parse sequential local file headers; preserve anything before/after cleanly
    pos = 0
    n = len(data)
    skeleton = bytearray()
    entries: List[Tuple[int, bytes]] = []
    found_deflate = False

    while pos + 30 <= n and data[pos : pos + 4] == b"PK\x03\x04":
        flags, method, _, _, _, comp_size, _, fn_len, ex_len = struct.unpack_from(
            "<HHHHIIIHH", data, pos + 6
        )
        if flags & 0x08:  # Data descriptor present -> skip zip repack safely
            return None
        hdr_end = pos + 30 + fn_len + ex_len
        data_end = hdr_end + comp_size
        if data_end > n:
            return None
        skeleton.extend(data[pos:hdr_end])
        comp_payload = data[hdr_end:data_end]
        if method == 8 and comp_size > 0:
            try:
                dec = zlib.decompressobj(wbits=-15)
                raw = dec.decompress(comp_payload) + dec.flush()
                if dec.unused_data:
                    return None
            except zlib.error:
                return None
            level = _find_matching_zlib_level(raw, comp_payload)
            if level is None:
                return None
            found_deflate = True
            entries.append((level, raw))
        else:
            entries.append((0, comp_payload))
        pos = data_end

    if not found_deflate or not entries:
        return None

    tail = data[pos:]
    out = bytearray([2])
    out.extend(encode_uvarint(len(entries)))
    out.extend(encode_uvarint(len(skeleton)))
    out.extend(skeleton)
    out.extend(encode_uvarint(len(tail)))
    out.extend(tail)
    for level, payload in entries:
        out.append(level)
        out.extend(encode_uvarint(len(payload)))
        out.extend(payload)
    return bytes(out)


def _repack_png(data: bytes) -> bytes | None:
    if len(data) < 45 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    n = len(data)
    prefix_chunks = bytearray()
    suffix_chunks = bytearray()
    idat_stream = bytearray()
    idat_split_sizes: List[int] = []
    seen_iend = False

    while pos + 12 <= n:
        ln = struct.unpack_from(">I", data, pos)[0]
        tag = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + ln
        if chunk_end > n:
            return None
        payload = data[pos + 8 : pos + 8 + ln]
        expected_crc = struct.unpack_from(">I", data, pos + 8 + ln)[0]
        if (zlib.crc32(tag + payload) & 0xFFFFFFFF) != expected_crc:
            return None

        if tag == b"IDAT":
            if suffix_chunks:
                return None
            idat_stream.extend(payload)
            idat_split_sizes.append(ln)
        else:
            if not idat_split_sizes:
                prefix_chunks.extend(data[pos:chunk_end])
            else:
                suffix_chunks.extend(data[pos:chunk_end])
            if tag == b"IEND":
                seen_iend = True
                pos = chunk_end
                break
        pos = chunk_end

    if not seen_iend or pos != n or not idat_stream:
        return None

    try:
        scanlines = zlib.decompress(bytes(idat_stream))
    except zlib.error:
        return None

    matched_level = None
    for level in (9, 6, 8, 7, 5, 4, 3, 2, 1):
        if zlib.compress(scanlines, level=level) == bytes(idat_stream):
            matched_level = level
            break
    if matched_level is None:
        return None

    out = bytearray([3, matched_level])
    out.extend(encode_uvarint(len(prefix_chunks)))
    out.extend(prefix_chunks)
    out.extend(encode_uvarint(len(suffix_chunks)))
    out.extend(suffix_chunks)
    out.extend(encode_uvarint(len(idat_split_sizes)))
    for sz in idat_split_sizes:
        out.extend(encode_uvarint(sz))
    out.extend(scanlines)
    return bytes(out)


def repack_forward(data: bytes) -> bytes | None:
    """Unpack GZIP, ZIP, or PNG zlib streams when exact bit-level reconstruction is verified."""
    gz = _repack_gzip(data)
    if gz is not None:
        return gz
    png = _repack_png(data)
    if png is not None:
        return png
    return _repack_zip(data)


def repack_inverse(payload: bytes) -> bytes:
    """Re-pack GZIP or ZIP deflate streams bit-for-bit."""
    if not payload:
        raise CorruptedArchiveError("Empty REPACK payload")
    kind = payload[0]
    if kind == 1:
        if len(payload) < 11:
            raise CorruptedArchiveError("Truncated REPACK GZIP payload")
        level = payload[1]
        hdr_len, off = decode_uvarint(payload, 2)
        if off + hdr_len + 8 > len(payload):
            raise CorruptedArchiveError("Truncated REPACK GZIP header/trailer")
        header = payload[off : off + hdr_len]
        off += hdr_len
        trailer = payload[off : off + 8]
        off += 8
        if off >= len(payload):
            raise CorruptedArchiveError("Truncated REPACK GZIP inner transform")
        inner_tid = payload[off]
        inner_payload = payload[off + 1 :]
        if inner_tid == TRANSFORM_RAW:
            raw = inner_payload
        elif inner_tid == TRANSFORM_COLUMNAR:
            raw = columnar_inverse(inner_payload)
        elif inner_tid == TRANSFORM_DELTA:
            raw = delta_inverse(inner_payload)
        else:
            raise UnsupportedFeatureError(
                f"Unknown REPACK inner transform: {inner_tid}"
            )
        comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=-15)
        deflated = comp.compress(raw) + comp.flush()
        return header + deflated + trailer
    if kind == 2:
        n_entries, off = decode_uvarint(payload, 1)
        skel_len, off = decode_uvarint(payload, off)
        if off + skel_len > len(payload):
            raise CorruptedArchiveError("Truncated REPACK ZIP skeleton")
        skeleton = payload[off : off + skel_len]
        off += skel_len
        tail_len, off = decode_uvarint(payload, off)
        if off + tail_len > len(payload):
            raise CorruptedArchiveError("Truncated REPACK ZIP tail")
        tail = payload[off : off + tail_len]
        off += tail_len

        out = bytearray()
        skel_pos = 0
        for _ in range(n_entries):
            if (
                skel_pos + 30 > len(skeleton)
                or skeleton[skel_pos : skel_pos + 4] != b"PK\x03\x04"
            ):
                raise CorruptedArchiveError("Corrupted REPACK ZIP skeleton")
            fn_len, ex_len = struct.unpack_from("<HH", skeleton, skel_pos + 26)
            hdr_end = skel_pos + 30 + fn_len + ex_len
            out.extend(skeleton[skel_pos:hdr_end])
            skel_pos = hdr_end

            if off >= len(payload):
                raise CorruptedArchiveError("Truncated REPACK ZIP entry")
            level = payload[off]
            plen, off = decode_uvarint(payload, off + 1)
            if off + plen > len(payload):
                raise CorruptedArchiveError("Truncated REPACK ZIP entry payload")
            raw = payload[off : off + plen]
            off += plen
            if level == 0:
                out.extend(raw)
            else:
                comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=-15)
                out.extend(comp.compress(raw) + comp.flush())
        if skel_pos != len(skeleton) or off != len(payload):
            raise CorruptedArchiveError("REPACK ZIP length mismatch")
        out.extend(tail)
        return bytes(out)
    if kind == 3:
        if len(payload) < 6:
            raise CorruptedArchiveError("Truncated REPACK PNG payload")
        level = payload[1]
        pref_len, off = decode_uvarint(payload, 2)
        if off + pref_len > len(payload):
            raise CorruptedArchiveError("Truncated REPACK PNG prefix")
        prefix_chunks = payload[off : off + pref_len]
        off += pref_len
        suf_len, off = decode_uvarint(payload, off)
        if off + suf_len > len(payload):
            raise CorruptedArchiveError("Truncated REPACK PNG suffix")
        suffix_chunks = payload[off : off + suf_len]
        off += suf_len
        n_idats, off = decode_uvarint(payload, off)
        split_sizes: List[int] = []
        for _ in range(n_idats):
            sz, off = decode_uvarint(payload, off)
            split_sizes.append(sz)
        scanlines = payload[off:]
        idat_bytes = zlib.compress(scanlines, level=level)
        if sum(split_sizes) != len(idat_bytes):
            raise CorruptedArchiveError("REPACK PNG IDAT split length mismatch")

        out = bytearray(b"\x89PNG\r\n\x1a\n")
        out.extend(prefix_chunks)
        ipos = 0
        for sz in split_sizes:
            part = idat_bytes[ipos : ipos + sz]
            ipos += sz
            out.extend(struct.pack(">I", sz))
            out.extend(b"IDAT")
            out.extend(part)
            out.extend(struct.pack(">I", zlib.crc32(b"IDAT" + part) & 0xFFFFFFFF))
        out.extend(suffix_chunks)
        return bytes(out)

    raise UnsupportedFeatureError(f"Unknown REPACK kind: {kind}")


# ---------------------------------------------------------------------------
# 7. 2nd-Order Finite-Difference / Newton Polynomial Predictor (PRED2)
# ---------------------------------------------------------------------------


def _pred2_encode(data: bytes, word_size: int) -> bytes:
    fmt_char = "H" if word_size == 2 else "I"
    mask = 0xFFFF if word_size == 2 else 0xFFFFFFFF
    n_words = len(data) // word_size
    vals = struct.unpack_from(f"<{n_words}{fmt_char}", data, 0)
    tail = data[n_words * word_size :]

    out = bytearray([word_size])
    out.extend(encode_uvarint(len(tail)))
    if n_words == 0:
        out.extend(tail)
        return bytes(out)

    diffs = [0] * n_words
    for i in range(n_words):
        if i < 2:
            diffs[i] = vals[i]
        else:
            pred = (2 * vals[i - 1] - vals[i - 2]) & mask
            diffs[i] = (vals[i] - pred) & mask

    out.extend(struct.pack(f"<{n_words}{fmt_char}", *diffs))
    out.extend(tail)
    return bytes(out)


def pred2_forward(data: bytes) -> bytes | None:
    """Apply 2nd-order Newton finite-difference prediction when entropy drops sharply."""
    if len(data) < 64:
        return None
    sample_len = min(len(data), 16384)
    sample = data[: sample_len - (sample_len % 4)]
    if len(sample) < 32:
        return None
    base_ent = shannon_entropy(sample)

    best_ws = None
    best_ent = base_ent - 0.35
    for ws in (4, 2):
        enc_sample = _pred2_encode(sample, ws)[2:]
        ent = shannon_entropy(enc_sample)
        if ent < best_ent:
            best_ent = ent
            best_ws = ws

    if best_ws is None:
        return None
    return _pred2_encode(data, best_ws)


def pred2_inverse(payload: bytes) -> bytes:
    """Invert 2nd-order Newton finite-difference prediction."""
    if len(payload) < 2:
        raise CorruptedArchiveError("Truncated PRED2 payload")
    ws = payload[0]
    if ws not in (2, 4):
        raise CorruptedArchiveError(f"Invalid PRED2 word size: {ws}")
    tail_len, off = decode_uvarint(payload, 1)
    body_len = len(payload) - off - tail_len
    if body_len < 0 or body_len % ws != 0:
        raise CorruptedArchiveError("Corrupted PRED2 length")

    fmt_char = "H" if ws == 2 else "I"
    mask = 0xFFFF if ws == 2 else 0xFFFFFFFF
    n_words = body_len // ws
    diffs = struct.unpack_from(f"<{n_words}{fmt_char}", payload, off)
    tail = payload[off + body_len :]

    vals = [0] * n_words
    for i in range(n_words):
        if i < 2:
            vals[i] = diffs[i]
        else:
            pred = (2 * vals[i - 1] - vals[i - 2]) & mask
            vals[i] = (pred + diffs[i]) & mask

    return struct.pack(f"<{n_words}{fmt_char}", *vals) + tail


# ---------------------------------------------------------------------------
# 8. Middle-Out Hierarchical CDF 5/3 Integer Lifting Wavelet (MIDOUT)
# ---------------------------------------------------------------------------


def _to_signed(v: int, bits: int) -> int:
    half = 1 << (bits - 1)
    return v - (1 << bits) if v >= half else v


def _cdf53_forward_step(
    arr: List[int], bits: int, mask: int
) -> Tuple[List[int], List[int]]:
    even = arr[0::2]
    odd = arr[1::2]
    le = len(even)
    lo = len(odd)
    d = [0] * lo
    for i in range(lo):
        left = _to_signed(even[i], bits)
        right = _to_signed(even[i + 1], bits) if i + 1 < le else left
        d[i] = (odd[i] - ((left + right) >> 1)) & mask

    s = [0] * le
    for i in range(le):
        dl = (
            _to_signed(d[i - 1], bits)
            if i > 0
            else (_to_signed(d[0], bits) if lo > 0 else 0)
        )
        dr = (
            _to_signed(d[i], bits)
            if i < lo
            else (_to_signed(d[-1], bits) if lo > 0 else 0)
        )
        s[i] = (even[i] + ((dl + dr + 2) >> 2)) & mask
    return s, d


def _cdf53_inverse_step(s: List[int], d: List[int], bits: int, mask: int) -> List[int]:
    le = len(s)
    lo = len(d)
    even = [0] * le
    for i in range(le):
        dl = (
            _to_signed(d[i - 1], bits)
            if i > 0
            else (_to_signed(d[0], bits) if lo > 0 else 0)
        )
        dr = (
            _to_signed(d[i], bits)
            if i < lo
            else (_to_signed(d[-1], bits) if lo > 0 else 0)
        )
        even[i] = (s[i] - ((dl + dr + 2) >> 2)) & mask

    odd = [0] * lo
    for i in range(lo):
        left = _to_signed(even[i], bits)
        right = _to_signed(even[i + 1], bits) if i + 1 < le else left
        odd[i] = (d[i] + ((left + right) >> 1)) & mask

    out = [0] * (le + lo)
    out[0::2] = even
    out[1::2] = odd
    return out


def midout_encode_ws(data: bytes, ws: int, max_levels: int = 4) -> bytes:
    """Apply multi-scale Middle-Out CDF 5/3 integer lifting wavelet."""
    fmt_char = {1: "B", 2: "H", 4: "I"}[ws]
    bits = ws * 8
    mask = (1 << bits) - 1
    n_words = len(data) // ws
    vals = list(struct.unpack_from(f"<{n_words}{fmt_char}", data, 0))
    tail = data[n_words * ws :]

    details: List[List[int]] = []
    curr = vals
    for _ in range(max_levels):
        if len(curr) < 4:
            break
        s, d = _cdf53_forward_step(curr, bits, mask)
        details.append(d)
        curr = s

    out = bytearray([ws, len(details)])
    out.extend(encode_uvarint(n_words))
    out.extend(encode_uvarint(len(tail)))
    out.extend(struct.pack(f"<{len(curr)}{fmt_char}", *curr))
    for d in reversed(details):
        out.extend(struct.pack(f"<{len(d)}{fmt_char}", *d))
    out.extend(tail)
    return bytes(out)


def midout_forward(data: bytes) -> bytes | None:
    """Select optimal word width for Middle-Out CDF 5/3 Wavelet lifting."""
    if len(data) < 64:
        return None
    sample_len = min(len(data), 16384)
    sample = data[: sample_len - (sample_len % 4)]
    if len(sample) < 32:
        return None
    base_ent = shannon_entropy(sample)

    best_ws = None
    best_ent = base_ent - 0.15
    for ws in (4, 2, 1):
        enc = midout_encode_ws(sample, ws)
        ent = shannon_entropy(enc[4:])
        if ent < best_ent:
            best_ent = ent
            best_ws = ws

    if best_ws is None:
        return None
    return midout_encode_ws(data, best_ws)


def midout_inverse(payload: bytes) -> bytes:
    """Invert Middle-Out CDF 5/3 integer lifting wavelet."""
    if len(payload) < 4:
        raise CorruptedArchiveError("Truncated MIDOUT payload")
    ws = payload[0]
    if ws not in (1, 2, 4):
        raise CorruptedArchiveError(f"Invalid MIDOUT word size: {ws}")
    levels = payload[1]
    n_words, off = decode_uvarint(payload, 2)
    tail_len, off = decode_uvarint(payload, off)
    if off + n_words * ws + tail_len != len(payload):
        raise CorruptedArchiveError("MIDOUT length mismatch")

    fmt_char = {1: "B", 2: "H", 4: "I"}[ws]
    bits = ws * 8
    mask = (1 << bits) - 1

    # Compute band sizes forward
    lengths = []
    cur_len = n_words
    for _ in range(levels):
        lo = cur_len // 2
        le = (cur_len + 1) // 2
        lengths.append(lo)
        cur_len = le

    curr = list(struct.unpack_from(f"<{cur_len}{fmt_char}", payload, off))
    off += cur_len * ws
    for lo in reversed(lengths):
        d = list(struct.unpack_from(f"<{lo}{fmt_char}", payload, off))
        off += lo * ws
        curr = _cdf53_inverse_step(curr, d, bits, mask)

    tail = payload[off:]
    return struct.pack(f"<{len(curr)}{fmt_char}", *curr) + tail


# ---------------------------------------------------------------------------
# 9. RePair Global Context-Free Grammar Compression (GRAMMAR)
# ---------------------------------------------------------------------------


def grammar_forward(data: bytes, max_rules: int = 512) -> bytes | None:
    """Build a global hierarchical RePair grammar over repeating byte digrams."""
    n = len(data)
    if n < 256:
        return None

    seq = list(data)
    rules: List[Tuple[int, int]] = []
    next_sym = 256

    for _ in range(16):
        if len(rules) >= max_rules or len(seq) < 32:
            break
        pair_counts: Counter[Tuple[int, int]] = Counter()
        for i in range(len(seq) - 1):
            pair_counts[(seq[i], seq[i + 1])] += 1

        used: set[int] = set()
        replacements: dict[Tuple[int, int], int] = {}
        for pair, freq in pair_counts.most_common(64):
            if freq < 4 or len(rules) >= max_rules:
                break
            a, b = pair
            if a in used or b in used:
                continue
            used.add(a)
            used.add(b)
            sym = next_sym
            next_sym += 1
            rules.append(pair)
            replacements[pair] = sym

        if not replacements:
            break

        new_seq: List[int] = []
        i = 0
        slen = len(seq)
        while i < slen:
            if i + 1 < slen:
                sym = replacements.get((seq[i], seq[i + 1]))
                if sym is not None:
                    new_seq.append(sym)
                    i += 2
                    continue
            new_seq.append(seq[i])
            i += 1
        seq = new_seq

    if not rules:
        return None

    out = bytearray(encode_uvarint(len(rules)))
    for a, b in rules:
        out.extend(encode_uvarint(a))
        out.extend(encode_uvarint(b))
    out.extend(encode_uvarint(len(seq)))
    for sym in seq:
        out.extend(encode_uvarint(sym))

    if len(out) >= n:
        return None
    return bytes(out)


def grammar_inverse(payload: bytes) -> bytes:
    """Expand RePair global context-free grammar back to original bytes."""
    n_rules, off = decode_uvarint(payload, 0)
    table: List[bytes] = [bytes([i]) for i in range(256)]
    for _ in range(n_rules):
        a, off = decode_uvarint(payload, off)
        b, off = decode_uvarint(payload, off)
        if a >= len(table) or b >= len(table):
            raise CorruptedArchiveError("Invalid grammar rule reference")
        table.append(table[a] + table[b])

    seq_len, off = decode_uvarint(payload, off)
    out = bytearray()
    for _ in range(seq_len):
        sym, off = decode_uvarint(payload, off)
        if sym >= len(table):
            raise CorruptedArchiveError("Invalid grammar sequence symbol")
        out.extend(table[sym])
    if off != len(payload):
        raise CorruptedArchiveError("Trailing bytes in grammar payload")
    return bytes(out)


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------


def apply_transform(transform_id: int, data: bytes) -> bytes | None:
    """Apply transform by ID. Returns transformed bytes or None if not applicable."""
    if transform_id == TRANSFORM_RAW:
        return data
    if transform_id == TRANSFORM_DELTA:
        return best_delta_candidate(data)
    if transform_id == TRANSFORM_BWT:
        return bwt_mtf_forward(data)
    if transform_id == TRANSFORM_COLUMNAR:
        return columnar_forward(data)
    if transform_id == TRANSFORM_BCJ:
        return bcj_forward(data)
    if transform_id == TRANSFORM_DICT:
        return dict_forward(data)
    if transform_id == TRANSFORM_REPACK:
        return repack_forward(data)
    if transform_id == TRANSFORM_PRED2:
        return pred2_forward(data)
    if transform_id == TRANSFORM_MIDOUT:
        return midout_forward(data)
    if transform_id == TRANSFORM_GRAMMAR:
        return grammar_forward(data)
    if transform_id == TRANSFORM_PRANK:
        return prank_forward(data) if len(data) >= 64 else None
    raise UnsupportedFeatureError(f"Unknown transform ID: {transform_id}")


def invert_transform(transform_id: int, payload: bytes) -> bytes:
    """Invert transform by ID back to exact original bytes."""
    if transform_id == TRANSFORM_RAW:
        return payload
    if transform_id == TRANSFORM_DELTA:
        return delta_inverse(payload)
    if transform_id == TRANSFORM_BWT:
        return bwt_mtf_inverse(payload)
    if transform_id == TRANSFORM_COLUMNAR:
        return columnar_inverse(payload)
    if transform_id == TRANSFORM_BCJ:
        return bcj_inverse(payload)
    if transform_id == TRANSFORM_DICT:
        return dict_inverse(payload)
    if transform_id == TRANSFORM_REPACK:
        return repack_inverse(payload)
    if transform_id == TRANSFORM_PRED2:
        return pred2_inverse(payload)
    if transform_id == TRANSFORM_MIDOUT:
        return midout_inverse(payload)
    if transform_id == TRANSFORM_GRAMMAR:
        return grammar_inverse(payload)
    if transform_id == TRANSFORM_PRANK:
        return prank_inverse(payload)
    raise UnsupportedFeatureError(f"Unknown transform ID: {transform_id}")
