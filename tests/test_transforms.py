"""Tests for all invertible pre-conditioning transforms."""

import gzip
import io
import os
import struct
import zipfile

from blackhole.transforms import (
    bcj_forward,
    bcj_inverse,
    bwt_mtf_forward,
    bwt_mtf_inverse,
    columnar_forward,
    columnar_inverse,
    delta_forward,
    delta_inverse,
    dict_forward,
    dict_inverse,
    pred2_forward,
    pred2_inverse,
    repack_forward,
    repack_inverse,
)


def test_delta_roundtrip_all_strides_and_modes() -> None:
    raw = bytes((i * 7 + (i // 3)) & 0xFF for i in range(500))
    for stride in (1, 2, 4, 8):
        for xor_mode in (False, True):
            enc = delta_forward(raw, stride=stride, xor_mode=xor_mode)
            assert delta_inverse(enc) == raw


def test_bwt_mtf_rle0_roundtrip() -> None:
    for data in (b"", b"A", b"BANANA" * 50, bytes(range(256)) * 10, os.urandom(1024)):
        enc = bwt_mtf_forward(data, chunk_size=512)
        assert bwt_mtf_inverse(enc) == data


def test_columnar_roundtrip_preserves_exact_bytes() -> None:
    csv_crlf = b"id,name,score\r\n1,alice,99.5\r\n2,bob,88.0\r\n" * 20
    # Also test without trailing newline and with varying field counts
    mixed = csv_crlf + b"3,charlie\r\n4,dana,100.0,extra"
    enc = columnar_forward(mixed)
    assert enc is not None
    assert columnar_inverse(enc) == mixed


def test_bcj_roundtrip_arbitrary_bytes() -> None:
    # Include packed 0xE8/0xE9 sequences and edge offsets
    blob = bytearray(os.urandom(2048))
    for pos in (0, 5, 100, 500, 1024, 2040):
        blob[pos] = 0xE8 if pos % 2 == 0 else 0xE9
        struct.pack_into("<I", blob, pos + 1, 0xFFFFFEF0)
    raw = bytes(blob)
    enc = bcj_forward(raw)
    assert enc != raw
    assert bcj_inverse(enc) == raw


def test_dict_roundtrip() -> None:
    text = b'{"service":"gateway","endpoint":"/api/v2/telemetry","status":200}\n' * 40
    enc = dict_forward(text)
    assert enc is not None
    assert len(enc) < len(text)
    assert dict_inverse(enc) == text


def test_repack_gzip_bit_exact() -> None:
    inner = b"hello blackhole container compression!\n" * 100
    for lvl in (1, 6, 9):
        gz = gzip.compress(inner, compresslevel=lvl)
        unpacked = repack_forward(gz)
        assert unpacked is not None
        assert repack_inverse(unpacked) == gz


def test_repack_zip_bit_exact() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        zf.writestr("a.txt", "alpha " * 200)
        zf.writestr("b.json", '{"key":"value"}\n' * 100)
    zip_bytes = buf.getvalue()
    unpacked = repack_forward(zip_bytes)
    assert unpacked is not None
    assert repack_inverse(unpacked) == zip_bytes


def test_repack_png_bit_exact_and_shrinks() -> None:
    from benchmarks.break_limit_experiments import _make_realistic_png
    from blackhole.archive import compress_bytes, decompress_bytes

    _, png = _make_realistic_png(128, 128)
    unpacked = repack_forward(png)
    assert unpacked is not None
    assert repack_inverse(unpacked) == png

    bh_arc = compress_bytes(png, mode="singularity", filename="test.png")
    assert decompress_bytes(bh_arc) == png
    assert len(bh_arc) < len(png)


def test_pred2_quadratic_roundtrip_and_crushes_signal() -> None:
    from blackhole.archive import compress_bytes, decompress_bytes

    vals = [((i * i * 97 + i * 31337 + 7) & 0xFFFFFFFF) for i in range(4096)]
    raw = struct.pack(f"<{len(vals)}I", *vals) + b"\xab\xcd"
    enc = pred2_forward(raw)
    assert enc is not None
    assert pred2_inverse(enc) == raw

    bh_arc = compress_bytes(raw, mode="singularity")
    assert decompress_bytes(bh_arc) == raw
    assert len(bh_arc) < 512
