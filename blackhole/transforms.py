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

from .cmix import bwt_forward, bwt_inverse
from .errors import CorruptedArchiveError, UnsupportedFeatureError

TRANSFORM_RAW = 0
TRANSFORM_DELTA = 1
TRANSFORM_BWT = 2
TRANSFORM_COLUMNAR = 3
TRANSFORM_BCJ = 4
TRANSFORM_DICT = 5
TRANSFORM_REPACK = 6

TRANSFORM_NAMES = {
    TRANSFORM_RAW: "RAW",
    TRANSFORM_DELTA: "DELT",
    TRANSFORM_BWT: "BWT+MTF+RLE0",
    TRANSFORM_COLUMNAR: "COLM",
    TRANSFORM_BCJ: "BCJ-x86",
    TRANSFORM_DICT: "DICT",
    TRANSFORM_REPACK: "REPACK",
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


def repack_forward(data: bytes) -> bytes | None:
    """Unpack GZIP or ZIP deflate streams when exact bit-level reconstruction is verified."""
    gz = _repack_gzip(data)
    if gz is not None:
        return gz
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

    raise UnsupportedFeatureError(f"Unknown REPACK kind: {kind}")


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
    raise UnsupportedFeatureError(f"Unknown transform ID: {transform_id}")
