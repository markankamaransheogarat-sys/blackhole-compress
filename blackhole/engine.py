"""Adaptive strategy-racing compression engine."""

from __future__ import annotations

import bz2
import lzma
import zlib
from dataclasses import dataclass
from typing import List, Literal, Tuple

from .cmix import cmix_compress, cmix_decompress, has_c_kernel
from .errors import UnsupportedFeatureError
from .transforms import (
    TRANSFORM_BCJ,
    TRANSFORM_BWT,
    TRANSFORM_COLUMNAR,
    TRANSFORM_DELTA,
    TRANSFORM_DICT,
    TRANSFORM_GRAMMAR,
    TRANSFORM_MIDOUT,
    TRANSFORM_NAMES,
    TRANSFORM_PRANK,
    TRANSFORM_PRED2,
    TRANSFORM_RAW,
    TRANSFORM_REPACK,
    apply_transform,
    invert_transform,
    shannon_entropy,
)

CODEC_STORE = 0
CODEC_ZLIB = 1
CODEC_BZ2 = 2
CODEC_LZMA = 3
CODEC_CMIX = 4

CODEC_NAMES = {
    CODEC_STORE: "STORE",
    CODEC_ZLIB: "ZLIB",
    CODEC_BZ2: "BZ2",
    CODEC_LZMA: "LZMA2",
    CODEC_CMIX: "BH-CMIX",
}

ModeType = Literal["fast", "balanced", "singularity", "cmix", "predict"]


@dataclass(frozen=True)
class EncodedChunk:
    """Compressed representation of a single deduplicated chunk."""

    orig_len: int
    transformed_len: int
    transform_id: int
    codec_id: int
    payload: bytes


def _compress_backend(codec_id: int, data: bytes, extreme: bool = True) -> bytes:
    if codec_id == CODEC_STORE:
        return data
    if codec_id == CODEC_ZLIB:
        return zlib.compress(data, level=9 if extreme else 6)
    if codec_id == CODEC_BZ2:
        return bz2.compress(data, compresslevel=9)
    if codec_id == CODEC_LZMA:
        preset = 9 | lzma.PRESET_EXTREME if extreme else 6
        return lzma.compress(data, format=lzma.FORMAT_XZ, preset=preset)
    if codec_id == CODEC_CMIX:
        return cmix_compress(data)
    raise UnsupportedFeatureError(f"Unknown codec ID: {codec_id}")


def _decompress_backend(codec_id: int, payload: bytes, expected_len: int) -> bytes:
    if codec_id == CODEC_STORE:
        return payload
    if codec_id == CODEC_ZLIB:
        return zlib.decompress(payload)
    if codec_id == CODEC_BZ2:
        return bz2.decompress(payload)
    if codec_id == CODEC_LZMA:
        return lzma.decompress(payload)
    if codec_id == CODEC_CMIX:
        return cmix_decompress(payload, expected_len)
    raise UnsupportedFeatureError(f"Unknown codec ID: {codec_id}")


def _looks_like_x86(data: bytes) -> bool:
    if len(data) < 256:
        return False
    sample = data[: min(len(data), 16384)]
    if sample[:4] == b"\x7fELF" or sample[:2] == b"MZ":
        return True
    e8_count = sample.count(0xE8)
    return e8_count >= max(8, len(sample) // 512)


def _looks_like_container(data: bytes) -> bool:
    return (
        (len(data) >= 18 and data[:3] == b"\x1f\x8b\x08")
        or (len(data) >= 30 and data[:4] == b"PK\x03\x04")
        or (len(data) >= 45 and data[:8] == b"\x89PNG\r\n\x1a\n")
    )


def compress_chunk(data: bytes, mode: ModeType = "balanced") -> EncodedChunk:
    """Race invertible transforms and entropy backends to minimize chunk size."""
    orig_len = len(data)
    if orig_len == 0:
        return EncodedChunk(
            orig_len=0,
            transformed_len=0,
            transform_id=TRANSFORM_RAW,
            codec_id=CODEC_STORE,
            payload=b"",
        )

    is_container = _looks_like_container(data)
    sample = data[: min(orig_len, 16384)]
    ent = shannon_entropy(sample)

    # Fast incompressible bypass (unless a nested container or delta/pred2/midout-compressible signal)
    delta_cand = apply_transform(TRANSFORM_DELTA, data)
    pred2_cand = apply_transform(TRANSFORM_PRED2, data)
    midout_cand = apply_transform(TRANSFORM_MIDOUT, data)
    if (
        ent > 7.93
        and not is_container
        and delta_cand is None
        and pred2_cand is None
        and midout_cand is None
    ):
        z_out = _compress_backend(CODEC_ZLIB, data, extreme=False)
        if len(z_out) < orig_len:
            return EncodedChunk(orig_len, orig_len, TRANSFORM_RAW, CODEC_ZLIB, z_out)
        return EncodedChunk(orig_len, orig_len, TRANSFORM_RAW, CODEC_STORE, data)

    # Candidate transforms to materialize once per chunk
    transform_candidates: dict[int, bytes] = {TRANSFORM_RAW: data}

    if delta_cand is not None:
        transform_candidates[TRANSFORM_DELTA] = delta_cand

    if pred2_cand is not None:
        transform_candidates[TRANSFORM_PRED2] = pred2_cand

    if midout_cand is not None:
        transform_candidates[TRANSFORM_MIDOUT] = midout_cand

    if is_container:
        rep = apply_transform(TRANSFORM_REPACK, data)
        if rep is not None:
            transform_candidates[TRANSFORM_REPACK] = rep

    colm = apply_transform(TRANSFORM_COLUMNAR, data)
    if colm is not None:
        transform_candidates[TRANSFORM_COLUMNAR] = colm

    if mode in ("balanced", "singularity") and _looks_like_x86(data):
        bcj = apply_transform(TRANSFORM_BCJ, data)
        if bcj is not None:
            transform_candidates[TRANSFORM_BCJ] = bcj

    if mode in ("balanced", "singularity", "predict"):
        prk = apply_transform(TRANSFORM_PRANK, data)
        if prk is not None:
            transform_candidates[TRANSFORM_PRANK] = prk

    if mode == "singularity":
        bwt = apply_transform(TRANSFORM_BWT, data)
        if bwt is not None:
            transform_candidates[TRANSFORM_BWT] = bwt
        dct = apply_transform(TRANSFORM_DICT, data)
        if dct is not None:
            transform_candidates[TRANSFORM_DICT] = dct
        grm = apply_transform(TRANSFORM_GRAMMAR, data)
        if grm is not None:
            transform_candidates[TRANSFORM_GRAMMAR] = grm

    # Determine codec set per mode
    c_ready = has_c_kernel()
    pairs: List[Tuple[int, int]] = []

    if mode == "fast":
        for tid in transform_candidates:
            pairs.append((tid, CODEC_ZLIB))
    elif mode == "cmix":
        for tid in transform_candidates:
            pairs.append((tid, CODEC_CMIX))
    elif mode == "predict":
        # Dedicated predictive-compression mode: race predictive transforms across CMIX & LZMA2
        for tid in transform_candidates:
            if tid in (
                TRANSFORM_PRANK,
                TRANSFORM_PRED2,
                TRANSFORM_MIDOUT,
                TRANSFORM_COLUMNAR,
                TRANSFORM_RAW,
            ):
                pairs.append((tid, CODEC_CMIX))
                pairs.append((tid, CODEC_LZMA))
    elif mode == "balanced":
        for tid in transform_candidates:
            pairs.append((tid, CODEC_LZMA))
            if c_ready and len(transform_candidates[tid]) <= 512 * 1024:
                pairs.append((tid, CODEC_CMIX))
    elif mode == "singularity":
        for tid in transform_candidates:
            pairs.append((tid, CODEC_LZMA))
            pairs.append((tid, CODEC_BZ2))
            if c_ready or len(transform_candidates[tid]) <= 32 * 1024:
                pairs.append((tid, CODEC_CMIX))
    else:
        raise ValueError(f"Unknown compression mode: {mode}")

    # Baseline best is STORE
    best = EncodedChunk(
        orig_len=orig_len,
        transformed_len=orig_len,
        transform_id=TRANSFORM_RAW,
        codec_id=CODEC_STORE,
        payload=data,
    )

    extreme = mode != "fast"
    for tid, cid in pairs:
        t_bytes = transform_candidates[tid]
        comp = _compress_backend(cid, t_bytes, extreme=extreme)
        if len(comp) < len(best.payload):
            best = EncodedChunk(
                orig_len=orig_len,
                transformed_len=len(t_bytes),
                transform_id=tid,
                codec_id=cid,
                payload=comp,
            )

    return best


def decompress_chunk(chunk: EncodedChunk) -> bytes:
    """Decompress and invert transform on a single chunk back to exact original bytes."""
    if chunk.orig_len == 0:
        return b""
    transformed = _decompress_backend(
        chunk.codec_id, chunk.payload, chunk.transformed_len
    )
    if len(transformed) != chunk.transformed_len:
        raise UnsupportedFeatureError(
            f"Decoded length mismatch: {len(transformed)} != {chunk.transformed_len}"
        )
    restored = invert_transform(chunk.transform_id, transformed)
    if len(restored) != chunk.orig_len:
        raise UnsupportedFeatureError(
            f"Restored chunk length mismatch: {len(restored)} != {chunk.orig_len}"
        )
    return restored


def describe_pipeline(transform_id: int, codec_id: int) -> str:
    """Human-readable pipeline label, e.g. 'COLM+LZMA2' or 'RAW+BH-CMIX'."""
    t_name = TRANSFORM_NAMES.get(transform_id, f"T{transform_id}")
    c_name = CODEC_NAMES.get(codec_id, f"C{codec_id}")
    if transform_id == TRANSFORM_RAW:
        return c_name
    return f"{t_name}+{c_name}"
