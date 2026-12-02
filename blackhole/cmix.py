"""PAQ-style 11-model Context-Mixing Adaptive Arithmetic Coder, PRANK predictor, and BWT kernel.

Uses an auto-compiled C99 shared library (`csrc/bh_cmix.c`) when a C compiler
is available, and provides a bit-compatible pure-Python fallback so archives
are 100% portable across any Python 3.10+ environment.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Literal, Optional, Tuple

from .errors import BlackHoleError, CorruptedArchiveError

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "bh_cmix.c"
_LOAD_LOCK = threading.Lock()
_C_LIB: Optional[ctypes.CDLL] = None
_C_LOAD_ATTEMPTED = False

_AC_HALF = 0x80000000
_AC_QUARTER = 0x40000000
_AC_THREE_Q = 0xC0000000
_AC_MASK32 = 0xFFFFFFFF

_TAB_BITS_18 = 1 << 18
_TAB_BITS_19 = 1 << 19
_TAB_BITS_20 = 1 << 20
_MATCH_TAB_SIZE = 1 << 20
_MATCH_WINDOW = 1 << 22
_N_MODELS = 11


def _build_tables() -> Tuple[list[int], list[int]]:
    stretch = [0] * 4096
    squash = [0] * 4096
    for i in range(4096):
        p = (i + 0.5) / 4096.0
        val = int(round(256.0 * math.log(p / (1.0 - p))))
        stretch[i] = max(-2047, min(2047, val))
    for i in range(4096):
        d = (i - 2048) / 256.0
        sig = 4096.0 / (1.0 + math.exp(-d))
        ip = int(round(sig))
        squash[i] = max(1, min(4095, ip))
    return stretch, squash


_STRETCH_TAB, _SQUASH_TAB = _build_tables()


def _load_c_lib() -> Optional[ctypes.CDLL]:
    global _C_LIB, _C_LOAD_ATTEMPTED
    if _C_LOAD_ATTEMPTED:
        return _C_LIB
    with _LOAD_LOCK:
        if _C_LOAD_ATTEMPTED:
            return _C_LIB
        _C_LOAD_ATTEMPTED = True
        if not _CSRC_PATH.exists():
            return None
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            return None

        src_hash = hashlib.sha256(_CSRC_PATH.read_bytes()).hexdigest()[:16]
        cache_dir = Path(
            os.environ.get(
                "BLACKHOLE_CACHE_DIR", Path.home() / ".cache" / "blackhole-compress"
            )
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            cache_dir = Path(tempfile.gettempdir()) / "blackhole-compress"
            cache_dir.mkdir(parents=True, exist_ok=True)

        so_path = cache_dir / f"libbh_cmix_{src_hash}.so"
        if not so_path.exists():
            tmp_so = cache_dir / f"libbh_cmix_{src_hash}.{os.getpid()}.tmp.so"
            try:
                subprocess.run(
                    [
                        cc,
                        "-std=c99",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        str(_CSRC_PATH),
                        "-lm",
                        "-o",
                        str(tmp_so),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.replace(tmp_so, so_path)
            except (OSError, subprocess.SubprocessError):
                if tmp_so.exists():
                    tmp_so.unlink(missing_ok=True)
                return None

        try:
            lib = ctypes.CDLL(str(so_path))
            lib.bh_init.argtypes = []
            lib.bh_init.restype = None
            lib.bh_cmix_compress.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.bh_cmix_compress.restype = ctypes.c_int
            lib.bh_cmix_decompress.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
            ]
            lib.bh_cmix_decompress.restype = ctypes.c_int
            lib.bh_free.argtypes = [ctypes.c_void_p]
            lib.bh_free.restype = None
            lib.bh_prank_forward.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.bh_prank_forward.restype = ctypes.c_int
            lib.bh_prank_inverse.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.bh_prank_inverse.restype = ctypes.c_int
            lib.bh_bwt_forward.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.bh_bwt_forward.restype = ctypes.c_int
            lib.bh_bwt_inverse.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.bh_bwt_inverse.restype = ctypes.c_int
            lib.bh_init()
            _C_LIB = lib
        except OSError:
            _C_LIB = None
        return _C_LIB


def has_c_kernel() -> bool:
    """Return True if the high-speed C99 context-mixing kernel is active."""
    return _load_c_lib() is not None


def _c_buf(data: bytes):
    if not data:
        return (ctypes.c_uint8 * 1)(0)
    return (ctypes.c_uint8 * len(data)).from_buffer_copy(data)


def _hash32(a: int, b: int) -> int:
    h = ((a * 2654435761) ^ (b * 2246822519)) & _AC_MASK32
    h ^= h >> 15
    h = (h * 2246822519) & _AC_MASK32
    h ^= h >> 13
    return h


def _hash_bytes(hist: list[int], n: int, c0: int) -> int:
    h = (2166136261 ^ c0) & _AC_MASK32
    for i in range(n):
        h ^= hist[i]
        h = (h * 16777619) & _AC_MASK32
    h ^= h >> 16
    return h


def _is_word_byte(b: int) -> bool:
    return (97 <= b <= 122) or (65 <= b <= 90) or (48 <= b <= 57) or b == 95


def _byte_class(b: int) -> int:
    if 97 <= b <= 122:
        return 2
    if 65 <= b <= 90:
        return 3
    if 48 <= b <= 57:
        return 4
    if b in (32, 10, 13, 9):
        return 1
    if 33 <= b <= 126:
        return 5
    if b >= 128:
        return 6
    return 0


class _PyCmixModel:
    __slots__ = (
        "t0",
        "t1",
        "t2",
        "t3",
        "t4",
        "t6",
        "tw",
        "ts",
        "ts2",
        "tc",
        "sse",
        "match_tab",
        "weights",
    )

    def __init__(self) -> None:
        self.t0 = [0x8000] * 256
        self.t1 = [0x8000] * 65536
        self.t2 = [0x8000] * _TAB_BITS_19
        self.t3 = [0x8000] * _TAB_BITS_20
        self.t4 = [0x8000] * _TAB_BITS_20
        self.t6 = [0x8000] * _TAB_BITS_20
        self.tw = [0x8000] * _TAB_BITS_19
        self.ts = [0x8000] * _TAB_BITS_18
        self.ts2 = [0x8000] * _TAB_BITS_18
        self.tc = [0x8000] * _TAB_BITS_18
        self.sse = [0] * 8192
        for c in range(256):
            for q in range(32):
                p_init = max(1, min(4095, q * 128 + 64))
                self.sse[(c << 5) | q] = (p_init << 4) | 4
        self.match_tab = [0] * _MATCH_TAB_SIZE
        init_w = [112, 176, 240, 304, 304, 272, 240, 176, 176, 128, 384]
        self.weights = [init_w[:] for _ in range(2048)]


def _state_prob(s: int) -> int:
    p = s >> 4
    return 1 if p < 1 else (4095 if p > 4095 else p)


def _state_update(tab: list[int], idx: int, bit: int) -> None:
    st = tab[idx]
    p = st >> 4
    cnt = st & 0x0F
    rate = 2 + (cnt >> 2)
    if bit:
        p = min(4095, p + ((4096 - p) >> rate))
    else:
        p = max(1, p - (p >> rate))
    if cnt < 15:
        cnt += 1
    tab[idx] = (p << 4) | cnt


def _py_cmix_compress(data: bytes) -> bytes:
    if not data:
        return b""
    m = _PyCmixModel()
    out = bytearray()
    cur_byte = 0
    bit_pos = 0
    low = 0
    high = _AC_MASK32
    underflow = 0

    def emit_bit(b: int) -> None:
        nonlocal cur_byte, bit_pos
        cur_byte = ((cur_byte << 1) | b) & 0xFF
        bit_pos += 1
        if bit_pos == 8:
            out.append(cur_byte)
            cur_byte = 0
            bit_pos = 0

    def emit_follow(b: int) -> None:
        nonlocal underflow
        emit_bit(b)
        while underflow > 0:
            emit_bit(b ^ 1)
            underflow -= 1

    def encode_bit(prob: int, b: int) -> None:
        nonlocal low, high, underflow
        rng = high - low + 1
        mid = low + ((rng * (4096 - prob)) >> 12)
        if b == 0:
            high = mid - 1
        else:
            low = mid
        while True:
            if high < _AC_HALF:
                emit_follow(0)
                low = (low << 1) & _AC_MASK32
                high = ((high << 1) | 1) & _AC_MASK32
            elif low >= _AC_HALF:
                emit_follow(1)
                low = ((low - _AC_HALF) << 1) & _AC_MASK32
                high = (((high - _AC_HALF) << 1) | 1) & _AC_MASK32
            elif low >= _AC_QUARTER and high < _AC_THREE_Q:
                underflow += 1
                low = ((low - _AC_QUARTER) << 1) & _AC_MASK32
                high = (((high - _AC_QUARTER) << 1) | 1) & _AC_MASK32
            else:
                break

    hist = [0] * 8
    word_hash = 0
    col_pos = 0
    match_active = False
    match_ptr = 0
    match_len = 0

    n = len(data)
    for pos in range(n):
        if pos >= 4:
            h4 = _hash_bytes(hist, 4, 0) & (_MATCH_TAB_SIZE - 1)
            prev = m.match_tab[h4]
            m.match_tab[h4] = pos + 1
            if not match_active and prev != 0:
                mp = prev - 1
                if mp >= 4 and pos > mp and (pos - mp) < _MATCH_WINDOW:
                    if (
                        data[mp - 1] == hist[0]
                        and data[mp - 2] == hist[1]
                        and data[mp - 3] == hist[2]
                        and data[mp - 4] == hist[3]
                    ):
                        match_active = True
                        match_ptr = mp
                        match_len = 4

        byte_val = data[pos]
        c0 = 1
        h2_base = _hash_bytes(hist, 2, 0)
        h3_base = _hash_bytes(hist, 3, 0)
        h4_base = _hash_bytes(hist, 4, 0)
        h6_base = _hash_bytes(hist, 6, 0)
        s2_base = (hist[1] << 8) | hist[3]
        cls_base = (
            _byte_class(hist[0])
            | (_byte_class(hist[1]) << 3)
            | (_byte_class(hist[2]) << 6)
            | (_byte_class(hist[3]) << 9)
        )

        for b in range(7, -1, -1):
            bit = (byte_val >> b) & 1
            i0 = c0
            i1 = (hist[0] << 8) | c0
            i2 = _hash32(h2_base, c0) & (_TAB_BITS_19 - 1)
            i3 = _hash32(h3_base, c0) & (_TAB_BITS_20 - 1)
            i4 = _hash32(h4_base, c0) & (_TAB_BITS_20 - 1)
            i6 = _hash32(h6_base, c0) & (_TAB_BITS_20 - 1)
            iw = _hash32(word_hash, c0) & (_TAB_BITS_19 - 1)
            is_ = _hash32((hist[1] << 8) | (col_pos & 0x3F), c0) & (_TAB_BITS_18 - 1)
            is2 = _hash32(s2_base, c0) & (_TAB_BITS_18 - 1)
            ic = _hash32(cls_base, c0) & (_TAB_BITS_18 - 1)

            if match_active:
                m_pred = (data[match_ptr] >> b) & 1
                boost = min(1950, 400 + match_len * 180)
                pm = (2048 + boost) if m_pred else (2048 - boost)
            else:
                m_pred = 0
                pm = 2048

            p = (
                _state_prob(m.t0[i0]),
                _state_prob(m.t1[i1]),
                _state_prob(m.t2[i2]),
                _state_prob(m.t3[i3]),
                _state_prob(m.t4[i4]),
                _state_prob(m.t6[i6]),
                _state_prob(m.tw[iw]),
                _state_prob(m.ts[is_]),
                _state_prob(m.ts2[is2]),
                _state_prob(m.tc[ic]),
                pm,
            )

            ctx_mix = ((hist[0] & 0xE0) << 3) | c0
            w_row = m.weights[ctx_mix]
            total = 0
            for k in range(_N_MODELS):
                total += w_row[k] * _STRETCH_TAB[p[k]]
            logit = max(-2048, min(2047, total >> 11))
            p_mix = _SQUASH_TAB[logit + 2048]

            sse_idx = (c0 << 5) | (p_mix >> 7)
            p_sse = _state_prob(m.sse[sse_idx])
            p_final = max(1, min(4095, (p_mix + 3 * p_sse) >> 2))

            encode_bit(p_final, bit)

            _state_update(m.t0, i0, bit)
            _state_update(m.t1, i1, bit)
            _state_update(m.t2, i2, bit)
            _state_update(m.t3, i3, bit)
            _state_update(m.t4, i4, bit)
            _state_update(m.t6, i6, bit)
            _state_update(m.tw, iw, bit)
            _state_update(m.ts, is_, bit)
            _state_update(m.ts2, is2, bit)
            _state_update(m.tc, ic, bit)
            _state_update(m.sse, sse_idx, bit)

            err = (4096 if bit else 0) - p_mix
            for k in range(_N_MODELS):
                w = w_row[k] + ((err * _STRETCH_TAB[p[k]]) >> 16)
                w_row[k] = max(-32768, min(32768, w))

            if match_active and bit != m_pred:
                match_active = False
                match_len = 0
            c0 = (c0 << 1) | bit

        if match_active:
            match_ptr += 1
            if match_len < 64:
                match_len += 1
            if match_ptr >= pos:
                match_active = False

        for i in range(7, 0, -1):
            hist[i] = hist[i - 1]
        hist[0] = byte_val
        if _is_word_byte(byte_val):
            word_hash = (word_hash * 1315423911 + byte_val) & _AC_MASK32
        else:
            word_hash = 0
        col_pos = 0 if byte_val == 10 else col_pos + 1

    underflow += 1
    emit_follow(0 if low < _AC_QUARTER else 1)
    while bit_pos > 0:
        emit_bit(0)
    return bytes(out)


def _py_cmix_decompress(payload: bytes, out_len: int) -> bytes:
    if out_len == 0:
        return b""
    m = _PyCmixModel()
    out = bytearray(out_len)
    byte_pos = 0
    bit_pos = 0
    cur_byte = 0
    in_len = len(payload)

    def next_bit() -> int:
        nonlocal byte_pos, bit_pos, cur_byte
        if bit_pos == 0:
            cur_byte = payload[byte_pos] if byte_pos < in_len else 0
            if byte_pos < in_len:
                byte_pos += 1
            bit_pos = 8
        bit_pos -= 1
        return (cur_byte >> bit_pos) & 1

    low = 0
    high = _AC_MASK32
    code = 0
    for _ in range(32):
        code = ((code << 1) | next_bit()) & _AC_MASK32

    def decode_bit(prob: int) -> int:
        nonlocal low, high, code
        rng = high - low + 1
        mid = low + ((rng * (4096 - prob)) >> 12)
        if code < mid:
            bit = 0
            high = mid - 1
        else:
            bit = 1
            low = mid
        while True:
            if high < _AC_HALF:
                low = (low << 1) & _AC_MASK32
                high = ((high << 1) | 1) & _AC_MASK32
                code = ((code << 1) | next_bit()) & _AC_MASK32
            elif low >= _AC_HALF:
                low = ((low - _AC_HALF) << 1) & _AC_MASK32
                high = (((high - _AC_HALF) << 1) | 1) & _AC_MASK32
                code = (((code - _AC_HALF) << 1) | next_bit()) & _AC_MASK32
            elif low >= _AC_QUARTER and high < _AC_THREE_Q:
                low = ((low - _AC_QUARTER) << 1) & _AC_MASK32
                high = (((high - _AC_QUARTER) << 1) | 1) & _AC_MASK32
                code = (((code - _AC_QUARTER) << 1) | next_bit()) & _AC_MASK32
            else:
                break
        return bit

    hist = [0] * 8
    word_hash = 0
    col_pos = 0
    match_active = False
    match_ptr = 0
    match_len = 0

    for pos in range(out_len):
        if pos >= 4:
            h4 = _hash_bytes(hist, 4, 0) & (_MATCH_TAB_SIZE - 1)
            prev = m.match_tab[h4]
            m.match_tab[h4] = pos + 1
            if not match_active and prev != 0:
                mp = prev - 1
                if mp >= 4 and pos > mp and (pos - mp) < _MATCH_WINDOW:
                    if (
                        out[mp - 1] == hist[0]
                        and out[mp - 2] == hist[1]
                        and out[mp - 3] == hist[2]
                        and out[mp - 4] == hist[3]
                    ):
                        match_active = True
                        match_ptr = mp
                        match_len = 4

        c0 = 1
        h2_base = _hash_bytes(hist, 2, 0)
        h3_base = _hash_bytes(hist, 3, 0)
        h4_base = _hash_bytes(hist, 4, 0)
        h6_base = _hash_bytes(hist, 6, 0)
        s2_base = (hist[1] << 8) | hist[3]
        cls_base = (
            _byte_class(hist[0])
            | (_byte_class(hist[1]) << 3)
            | (_byte_class(hist[2]) << 6)
            | (_byte_class(hist[3]) << 9)
        )

        for b in range(7, -1, -1):
            i0 = c0
            i1 = (hist[0] << 8) | c0
            i2 = _hash32(h2_base, c0) & (_TAB_BITS_19 - 1)
            i3 = _hash32(h3_base, c0) & (_TAB_BITS_20 - 1)
            i4 = _hash32(h4_base, c0) & (_TAB_BITS_20 - 1)
            i6 = _hash32(h6_base, c0) & (_TAB_BITS_20 - 1)
            iw = _hash32(word_hash, c0) & (_TAB_BITS_19 - 1)
            is_ = _hash32((hist[1] << 8) | (col_pos & 0x3F), c0) & (_TAB_BITS_18 - 1)
            is2 = _hash32(s2_base, c0) & (_TAB_BITS_18 - 1)
            ic = _hash32(cls_base, c0) & (_TAB_BITS_18 - 1)

            if match_active:
                m_pred = (out[match_ptr] >> b) & 1
                boost = min(1950, 400 + match_len * 180)
                pm = (2048 + boost) if m_pred else (2048 - boost)
            else:
                m_pred = 0
                pm = 2048

            p = (
                _state_prob(m.t0[i0]),
                _state_prob(m.t1[i1]),
                _state_prob(m.t2[i2]),
                _state_prob(m.t3[i3]),
                _state_prob(m.t4[i4]),
                _state_prob(m.t6[i6]),
                _state_prob(m.tw[iw]),
                _state_prob(m.ts[is_]),
                _state_prob(m.ts2[is2]),
                _state_prob(m.tc[ic]),
                pm,
            )

            ctx_mix = ((hist[0] & 0xE0) << 3) | c0
            w_row = m.weights[ctx_mix]
            total = 0
            for k in range(_N_MODELS):
                total += w_row[k] * _STRETCH_TAB[p[k]]
            logit = max(-2048, min(2047, total >> 11))
            p_mix = _SQUASH_TAB[logit + 2048]

            sse_idx = (c0 << 5) | (p_mix >> 7)
            p_sse = _state_prob(m.sse[sse_idx])
            p_final = max(1, min(4095, (p_mix + 3 * p_sse) >> 2))

            bit = decode_bit(p_final)

            _state_update(m.t0, i0, bit)
            _state_update(m.t1, i1, bit)
            _state_update(m.t2, i2, bit)
            _state_update(m.t3, i3, bit)
            _state_update(m.t4, i4, bit)
            _state_update(m.t6, i6, bit)
            _state_update(m.tw, iw, bit)
            _state_update(m.ts, is_, bit)
            _state_update(m.ts2, is2, bit)
            _state_update(m.tc, ic, bit)
            _state_update(m.sse, sse_idx, bit)

            err = (4096 if bit else 0) - p_mix
            for k in range(_N_MODELS):
                w = w_row[k] + ((err * _STRETCH_TAB[p[k]]) >> 16)
                w_row[k] = max(-32768, min(32768, w))

            if match_active and bit != m_pred:
                match_active = False
                match_len = 0
            c0 = (c0 << 1) | bit

        byte_val = c0 & 0xFF
        out[pos] = byte_val

        if match_active:
            match_ptr += 1
            if match_len < 64:
                match_len += 1
            if match_ptr >= pos:
                match_active = False

        for i in range(7, 0, -1):
            hist[i] = hist[i - 1]
        hist[0] = byte_val
        if _is_word_byte(byte_val):
            word_hash = (word_hash * 1315423911 + byte_val) & _AC_MASK32
        else:
            word_hash = 0
        col_pos = 0 if byte_val == 10 else col_pos + 1

    return bytes(out)


def _slot_update(tab: list[int], idx: int, val: int) -> None:
    st = tab[idx]
    mask = st >> 16
    if mask == 0:
        tab[idx] = 0x010000 | val
    else:
        p1 = st & 0xFF
        if p1 != val:
            tab[idx] = 0x030000 | (p1 << 8) | val


def _collect_preds(
    c1: list[int],
    c2: list[int],
    c3: list[int],
    c4: list[int],
    cw: list[int],
    hist: list[int],
    word_hash: int,
) -> Tuple[list[int], bytearray]:
    i1 = hist[0]
    i2 = (hist[1] << 8) | hist[0]
    i3 = _hash_bytes(hist, 3, 0) & (_TAB_BITS_18 - 1)
    i4 = _hash_bytes(hist, 4, 0) & (_TAB_BITS_19 - 1)
    iw = _hash32(word_hash, 0) & (_TAB_BITS_18 - 1)

    slots = (c4[i4], c3[i3], cw[iw], c2[i2], c1[i1])
    cands: list[int] = []
    seen = bytearray(256)
    for st in slots:
        if st >> 16:
            p1 = st & 0xFF
            if not seen[p1]:
                seen[p1] = 1
                cands.append(p1)
    for st in slots:
        if (st >> 16) >= 3:
            p2 = (st >> 8) & 0xFF
            if not seen[p2]:
                seen[p2] = 1
                cands.append(p2)
    return cands, seen


def _py_prank_forward(data: bytes) -> bytes:
    n = len(data)
    c1 = [0] * 256
    c2 = [0] * 65536
    c3 = [0] * _TAB_BITS_18
    c4 = [0] * _TAB_BITS_19
    cw = [0] * _TAB_BITS_18
    mtf = list(range(256))
    hist = [0, 0, 0, 0]
    word_hash = 0
    top1_hits = 0
    top3_hits = 0
    out = bytearray(12)
    zero_run = 0

    def flush_zeros() -> None:
        nonlocal zero_run
        while zero_run > 0:
            zero_run -= 1
            out.append(zero_run & 1)
            zero_run >>= 1

    for actual in data:
        cands, seen = _collect_preds(c1, c2, c3, c4, cw, hist, word_hash)
        try:
            rank = cands.index(actual)
        except ValueError:
            r = len(cands)
            rank = r
            for sym in mtf:
                if sym == actual:
                    break
                if not seen[sym]:
                    r += 1
            rank = r

        if rank == 0:
            top1_hits += 1
        if rank < 3:
            top3_hits += 1

        if rank == 0:
            zero_run += 1
        else:
            if zero_run:
                flush_zeros()
            if rank < 254:
                out.append(rank + 1)
            else:
                out.append(255)
                out.append(rank - 254)

        i1 = hist[0]
        i2 = (hist[1] << 8) | hist[0]
        i3 = _hash_bytes(hist, 3, 0) & (_TAB_BITS_18 - 1)
        i4 = _hash_bytes(hist, 4, 0) & (_TAB_BITS_19 - 1)
        iw = _hash32(word_hash, 0) & (_TAB_BITS_18 - 1)
        _slot_update(c1, i1, actual)
        _slot_update(c2, i2, actual)
        _slot_update(c3, i3, actual)
        _slot_update(c4, i4, actual)
        _slot_update(cw, iw, actual)

        idx = mtf.index(actual)
        if idx > 0:
            mtf.pop(idx)
            mtf.insert(0, actual)

        hist[3], hist[2], hist[1], hist[0] = hist[2], hist[1], hist[0], actual
        word_hash = (
            ((word_hash * 1315423911 + actual) & _AC_MASK32)
            if _is_word_byte(actual)
            else 0
        )

    if zero_run:
        flush_zeros()

    struct.pack_into("<III", out, 0, n, top1_hits, top3_hits)
    return bytes(out)


def _py_prank_inverse(payload: bytes) -> bytes:
    if len(payload) < 12:
        raise CorruptedArchiveError("Truncated PRANK payload")
    orig_len, _, _ = struct.unpack_from("<III", payload, 0)
    if orig_len == 0:
        return b""

    c1 = [0] * 256
    c2 = [0] * 65536
    c3 = [0] * _TAB_BITS_18
    c4 = [0] * _TAB_BITS_19
    cw = [0] * _TAB_BITS_18
    mtf = list(range(256))
    hist = [0, 0, 0, 0]
    word_hash = 0

    out = bytearray(orig_len)
    in_pos = 12
    in_len = len(payload)
    out_pos = 0
    pending_zeros = 0

    while out_pos < orig_len:
        if pending_zeros > 0:
            pending_zeros -= 1
            rank = 0
        else:
            if in_pos >= in_len:
                raise CorruptedArchiveError("Truncated PRANK rank stream")
            b = payload[in_pos]
            in_pos += 1
            if b <= 1:
                run = b + 1
                weight = 2
                while in_pos < in_len and payload[in_pos] <= 1:
                    run += (payload[in_pos] + 1) * weight
                    in_pos += 1
                    weight <<= 1
                pending_zeros = run - 1
                rank = 0
            elif b < 255:
                rank = b - 1
            else:
                if in_pos >= in_len:
                    raise CorruptedArchiveError("Truncated PRANK escape")
                rank = 254 + payload[in_pos]
                in_pos += 1
                if rank > 255:
                    raise CorruptedArchiveError("Invalid PRANK rank")

        cands, seen = _collect_preds(c1, c2, c3, c4, cw, hist, word_hash)
        if rank < len(cands):
            actual = cands[rank]
        else:
            r = len(cands)
            actual = -1
            for sym in mtf:
                if not seen[sym]:
                    if r == rank:
                        actual = sym
                        break
                    r += 1
            if actual < 0:
                raise CorruptedArchiveError("PRANK symbol lookup failed")

        out[out_pos] = actual
        out_pos += 1

        i1 = hist[0]
        i2 = (hist[1] << 8) | hist[0]
        i3 = _hash_bytes(hist, 3, 0) & (_TAB_BITS_18 - 1)
        i4 = _hash_bytes(hist, 4, 0) & (_TAB_BITS_19 - 1)
        iw = _hash32(word_hash, 0) & (_TAB_BITS_18 - 1)
        _slot_update(c1, i1, actual)
        _slot_update(c2, i2, actual)
        _slot_update(c3, i3, actual)
        _slot_update(c4, i4, actual)
        _slot_update(cw, iw, actual)

        idx = mtf.index(actual)
        if idx > 0:
            mtf.pop(idx)
            mtf.insert(0, actual)

        hist[3], hist[2], hist[1], hist[0] = hist[2], hist[1], hist[0], actual
        word_hash = (
            ((word_hash * 1315423911 + actual) & _AC_MASK32)
            if _is_word_byte(actual)
            else 0
        )

    return bytes(out)


def _py_bwt_forward(data: bytes) -> Tuple[bytes, int]:
    n = len(data)
    if n == 0:
        return b"", 0
    if n == 1:
        return data, 0
    rk = list(data)
    sa = sorted(range(n), key=lambda i: rk[i])
    tmp = [0] * n
    classes = 1
    tmp[sa[0]] = 0
    for i in range(1, n):
        if rk[sa[i]] != rk[sa[i - 1]]:
            classes += 1
        tmp[sa[i]] = classes - 1
    rk = tmp
    k = 1
    while k < n and classes < n:
        sa.sort(key=lambda i: (rk[i], rk[(i + k) % n]))
        tmp = [0] * n
        classes = 1
        tmp[sa[0]] = 0
        for i in range(1, n):
            if (
                rk[sa[i]] != rk[sa[i - 1]]
                or rk[(sa[i] + k) % n] != rk[(sa[i - 1] + k) % n]
            ):
                classes += 1
            tmp[sa[i]] = classes - 1
        rk = tmp
        k <<= 1
    out = bytearray(n)
    prim = 0
    for i, p in enumerate(sa):
        if p == 0:
            prim = i
            out[i] = data[n - 1]
        else:
            out[i] = data[p - 1]
    return bytes(out), prim


def _py_bwt_inverse(data: bytes, primary_idx: int) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    if primary_idx >= n:
        raise CorruptedArchiveError("BWT primary index out of bounds")
    if n == 1:
        return data
    count = [0] * 256
    for b in data:
        count[b] += 1
    start = [0] * 256
    total = 0
    for c in range(256):
        start[c] = total
        total += count[c]
    lf = [0] * n
    for i, b in enumerate(data):
        lf[start[b]] = i
        start[b] += 1
    out = bytearray(n)
    p = primary_idx
    for i in range(n):
        p = lf[p]
        out[i] = data[p]
    return bytes(out)


def cmix_compress(
    data: bytes, backend: Literal["auto", "c", "python"] = "auto"
) -> bytes:
    """Compress `data` with the PAQ-style 11-model bit-level context mixer."""
    if not data:
        return b""
    use_c = backend == "c" or (backend == "auto" and has_c_kernel())
    if use_c:
        lib = _load_c_lib()
        if lib is None:
            if backend == "c":
                raise BlackHoleError(
                    "C99 context-mixing kernel requested but unavailable"
                )
        else:
            out_ptr = ctypes.POINTER(ctypes.c_uint8)()
            out_len = ctypes.c_size_t(0)
            rc = lib.bh_cmix_compress(
                _c_buf(data), len(data), ctypes.byref(out_ptr), ctypes.byref(out_len)
            )
            if rc != 0:
                raise BlackHoleError("C99 bh_cmix_compress failed")
            try:
                return ctypes.string_at(out_ptr, out_len.value)
            finally:
                lib.bh_free(out_ptr)
    return _py_cmix_compress(data)


def cmix_decompress(
    payload: bytes, orig_len: int, backend: Literal["auto", "c", "python"] = "auto"
) -> bytes:
    """Decompress `payload` back to `orig_len` bytes."""
    if orig_len == 0:
        return b""
    use_c = backend == "c" or (backend == "auto" and has_c_kernel())
    if use_c:
        lib = _load_c_lib()
        if lib is None:
            if backend == "c":
                raise BlackHoleError(
                    "C99 context-mixing kernel requested but unavailable"
                )
        else:
            out_buf = (ctypes.c_uint8 * orig_len)()
            rc = lib.bh_cmix_decompress(
                _c_buf(payload), len(payload), out_buf, orig_len
            )
            if rc != 0:
                raise CorruptedArchiveError("C99 bh_cmix_decompress failed")
            return bytes(out_buf)
    return _py_cmix_decompress(payload, orig_len)


def prank_forward(
    data: bytes, backend: Literal["auto", "c", "python"] = "auto"
) -> bytes:
    """Apply O(1) Online Multi-Order Predictive Rank Transform + RLE0."""
    use_c = backend == "c" or (backend == "auto" and has_c_kernel())
    if use_c:
        lib = _load_c_lib()
        if lib is None:
            if backend == "c":
                raise BlackHoleError("C99 PRANK kernel requested but unavailable")
        else:
            out_ptr = ctypes.POINTER(ctypes.c_uint8)()
            out_len = ctypes.c_size_t(0)
            t1 = ctypes.c_uint32(0)
            t3 = ctypes.c_uint32(0)
            rc = lib.bh_prank_forward(
                _c_buf(data),
                len(data),
                ctypes.byref(out_ptr),
                ctypes.byref(out_len),
                ctypes.byref(t1),
                ctypes.byref(t3),
            )
            if rc != 0:
                raise BlackHoleError("C99 bh_prank_forward failed")
            try:
                return ctypes.string_at(out_ptr, out_len.value)
            finally:
                lib.bh_free(out_ptr)
    return _py_prank_forward(data)


def prank_inverse(
    payload: bytes, backend: Literal["auto", "c", "python"] = "auto"
) -> bytes:
    """Invert PRANK predictive rank stream back to exact original bytes."""
    use_c = backend == "c" or (backend == "auto" and has_c_kernel())
    if use_c:
        lib = _load_c_lib()
        if lib is None:
            if backend == "c":
                raise BlackHoleError("C99 PRANK kernel requested but unavailable")
        else:
            out_ptr = ctypes.POINTER(ctypes.c_uint8)()
            out_len = ctypes.c_size_t(0)
            rc = lib.bh_prank_inverse(
                _c_buf(payload),
                len(payload),
                ctypes.byref(out_ptr),
                ctypes.byref(out_len),
            )
            if rc != 0:
                raise CorruptedArchiveError("C99 bh_prank_inverse failed")
            try:
                return ctypes.string_at(out_ptr, out_len.value)
            finally:
                lib.bh_free(out_ptr)
    return _py_prank_inverse(payload)


def prank_stats(payload: bytes) -> Tuple[int, int, int]:
    """Read (orig_len, top1_hits, top3_hits) from a PRANK header."""
    if len(payload) < 12:
        raise CorruptedArchiveError("Truncated PRANK header")
    return struct.unpack_from("<III", payload, 0)


def bwt_forward(
    data: bytes, backend: Literal["auto", "c", "python"] = "auto"
) -> Tuple[bytes, int]:
    """Compute forward Burrows-Wheeler Transform returning (transformed, primary_index)."""
    n = len(data)
    if n == 0:
        return b"", 0
    use_c = backend == "c" or (backend == "auto" and has_c_kernel())
    if use_c:
        lib = _load_c_lib()
        if lib is not None:
            out_buf = (ctypes.c_uint8 * n)()
            prim = ctypes.c_uint32(0)
            rc = lib.bh_bwt_forward(_c_buf(data), n, out_buf, ctypes.byref(prim))
            if rc == 0:
                return bytes(out_buf), int(prim.value)
    return _py_bwt_forward(data)


def bwt_inverse(
    data: bytes, primary_idx: int, backend: Literal["auto", "c", "python"] = "auto"
) -> bytes:
    """Invert Burrows-Wheeler Transform using O(n) LF-mapping."""
    n = len(data)
    if n == 0:
        return b""
    if primary_idx >= n:
        raise CorruptedArchiveError("BWT primary index out of bounds")
    use_c = backend == "c" or (backend == "auto" and has_c_kernel())
    if use_c:
        lib = _load_c_lib()
        if lib is not None:
            out_buf = (ctypes.c_uint8 * n)()
            rc = lib.bh_bwt_inverse(_c_buf(data), n, primary_idx, out_buf)
            if rc == 0:
                return bytes(out_buf)
    return _py_bwt_inverse(data, primary_idx)
