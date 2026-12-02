"""Tests for the PAQ-style Context-Mixing coder and C99/Python BWT kernels."""

import os
import pytest

from blackhole.cmix import (
    bwt_forward,
    bwt_inverse,
    cmix_compress,
    cmix_decompress,
    has_c_kernel,
    prank_forward,
    prank_inverse,
    prank_stats,
)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"A",
        b"AB",
        b"BANANA",
        b"aaaaaaabbbbbbbbcccccccddddddd",
        b"The quick brown fox jumps over the lazy dog. " * 25,
        bytes(range(256)) * 4,
    ],
)
def test_cmix_roundtrip_c_and_python_cross_compat(payload: bytes) -> None:
    py_comp = cmix_compress(payload, backend="python")
    assert cmix_decompress(py_comp, len(payload), backend="python") == payload

    if has_c_kernel():
        c_comp = cmix_compress(payload, backend="c")
        # C99 and Python kernels must produce bit-identical compressed streams
        assert c_comp == py_comp
        assert cmix_decompress(c_comp, len(payload), backend="python") == payload
        assert cmix_decompress(py_comp, len(payload), backend="c") == payload


def test_cmix_compresses_repetitive_text_strongly() -> None:
    text = b'{"event":"click","user":"alice","ok":true,"latency":12}\n' * 80
    comp = cmix_compress(text)
    assert len(comp) < len(text) * 0.15
    assert cmix_decompress(comp, len(text)) == text


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"X",
        b"BANANA",
        b"mississippi",
        b"\x00\x00\x00\x00",
        b"\xff\x00\xff\x00\xab\xcd" * 50,
        os.urandom(512),
    ],
)
def test_bwt_c_and_python_roundtrip(payload: bytes) -> None:
    py_t, py_p = bwt_forward(payload, backend="python")
    assert bwt_inverse(py_t, py_p, backend="python") == payload

    if has_c_kernel():
        c_t, c_p = bwt_forward(payload, backend="c")
        assert c_t == py_t
        assert bwt_inverse(c_t, c_p, backend="c") == payload
        assert bwt_inverse(c_t, c_p, backend="python") == payload


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"A",
        b'{"event":"click","user":"alice","ok":true}\n' * 40,
        bytes(range(256)) * 3,
        os.urandom(512),
    ],
)
def test_prank_c_and_python_cross_compat(payload: bytes) -> None:
    py_enc = prank_forward(payload, backend="python")
    assert prank_inverse(py_enc, backend="python") == payload

    if has_c_kernel():
        c_enc = prank_forward(payload, backend="c")
        assert c_enc == py_enc
        assert prank_inverse(c_enc, backend="python") == payload
        assert prank_inverse(py_enc, backend="c") == payload

    if len(payload) > 100 and payload.startswith(b'{"event"'):
        orig_len, t1, t3 = prank_stats(py_enc)
        assert orig_len == len(payload)
        assert t1 / orig_len > 0.85
        assert t3 >= t1
