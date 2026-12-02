"""BlackHole (.bh) container format, solid directory packing, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from .chunker import deduplicate_data
from .engine import (
    EncodedChunk,
    ModeType,
    compress_chunk,
    decompress_chunk,
    describe_pipeline,
)
from .errors import CorruptedArchiveError, IntegrityCheckError, UnsupportedFeatureError
from .transforms import decode_uvarint, encode_uvarint

MAGIC = b"BH01"
FLAG_IS_DIR = 0x01

_EXT_GROUPS = {
    ".json": "01_json",
    ".ndjson": "01_json",
    ".jsonl": "01_json",
    ".csv": "02_table",
    ".tsv": "02_table",
    ".log": "03_log",
    ".txt": "04_text",
    ".md": "04_text",
    ".py": "05_code",
    ".rs": "05_code",
    ".c": "05_code",
    ".h": "05_code",
    ".cpp": "05_code",
    ".js": "05_code",
    ".ts": "05_code",
    ".go": "05_code",
    ".html": "06_web",
    ".css": "06_web",
    ".xml": "06_web",
    ".gz": "07_container",
    ".zip": "07_container",
    ".docx": "07_container",
    ".xlsx": "07_container",
    ".jar": "07_container",
    ".png": "08_media",
    ".jpg": "08_media",
    ".jpeg": "08_media",
}


@dataclass(frozen=True)
class ArchiveStats:
    """Summary statistics extracted from or produced for a .bh archive."""

    original_bytes: int
    compressed_bytes: int
    ratio: float
    space_saved_pct: float
    is_dir: bool
    file_count: int
    total_chunks: int
    unique_chunks: int
    dedup_saved_bytes: int
    pipelines: Dict[str, int]
    sha256_hex: str


def _pack_container(
    stream: bytes,
    manifest_obj: dict,
    is_dir: bool,
    mode: ModeType,
    chunk_avg: int = 64 * 1024,
) -> Tuple[bytes, ArchiveStats]:
    digest = hashlib.sha256(stream).digest()
    manifest_raw = json.dumps(
        manifest_obj, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    manifest_comp = lzma.compress(manifest_raw, format=lzma.FORMAT_XZ, preset=6)

    # Keep small files or containers intact in a single chunk so transforms see full context
    if len(stream) <= 256 * 1024:
        plan = deduplicate_data(
            stream,
            min_size=max(len(stream), 1),
            avg_size=max(len(stream), 1),
            max_size=max(len(stream), 1),
        )
    else:
        plan = deduplicate_data(
            stream, min_size=16 * 1024, avg_size=chunk_avg, max_size=256 * 1024
        )

    encoded_chunks: List[EncodedChunk] = [
        compress_chunk(ch, mode=mode) for ch in plan.unique_chunks
    ]

    out = bytearray()
    out.extend(MAGIC)
    out.append(FLAG_IS_DIR if is_dir else 0)
    out.extend(digest)
    out.extend(encode_uvarint(len(stream)))
    out.extend(encode_uvarint(len(manifest_comp)))
    out.extend(manifest_comp)

    out.extend(encode_uvarint(len(encoded_chunks)))
    pipelines: Dict[str, int] = {}
    for ec in encoded_chunks:
        out.extend(encode_uvarint(ec.orig_len))
        out.extend(encode_uvarint(ec.transformed_len))
        out.append(ec.transform_id)
        out.append(ec.codec_id)
        out.extend(encode_uvarint(len(ec.payload)))
        out.extend(ec.payload)
        label = describe_pipeline(ec.transform_id, ec.codec_id)
        pipelines[label] = pipelines.get(label, 0) + 1

    out.extend(encode_uvarint(len(plan.chunk_indices)))
    for idx in plan.chunk_indices:
        out.extend(encode_uvarint(idx))

    blob = bytes(out)
    orig = len(stream)
    comp = len(blob)
    ratio = (orig / comp) if comp > 0 else 1.0
    saved_pct = ((orig - comp) / orig * 100.0) if orig > 0 else 0.0
    file_count = len(manifest_obj.get("files", [])) if is_dir else 1

    stats = ArchiveStats(
        original_bytes=orig,
        compressed_bytes=comp,
        ratio=ratio,
        space_saved_pct=saved_pct,
        is_dir=is_dir,
        file_count=file_count,
        total_chunks=len(plan.chunk_indices),
        unique_chunks=len(encoded_chunks),
        dedup_saved_bytes=plan.dedup_saved_bytes,
        pipelines=pipelines,
        sha256_hex=digest.hex(),
    )
    return blob, stats


def _parse_container(
    blob: bytes,
) -> Tuple[bool, bytes, int, dict, List[EncodedChunk], List[int]]:
    if len(blob) < 40 or blob[:4] != MAGIC:
        raise CorruptedArchiveError("Invalid BlackHole archive magic (expected BH01)")
    flags = blob[4]
    if flags & ~FLAG_IS_DIR:
        raise UnsupportedFeatureError(f"Unsupported archive flags: {flags:#x}")
    is_dir = bool(flags & FLAG_IS_DIR)
    expected_digest = blob[5:37]
    off = 37

    orig_stream_len, off = decode_uvarint(blob, off)
    manifest_len, off = decode_uvarint(blob, off)
    if off + manifest_len > len(blob):
        raise CorruptedArchiveError("Truncated archive manifest")
    manifest_comp = blob[off : off + manifest_len]
    off += manifest_len
    try:
        if manifest_comp.startswith(b"\xfd7zXZ\x00"):
            manifest_raw = lzma.decompress(manifest_comp)
        elif manifest_comp.startswith(b"{"):
            manifest_raw = manifest_comp
        else:
            manifest_raw = zlib.decompress(manifest_comp)
        manifest_obj = json.loads(manifest_raw.decode("utf-8"))
    except Exception as exc:
        raise CorruptedArchiveError(f"Corrupted archive manifest: {exc}") from exc

    n_unique, off = decode_uvarint(blob, off)
    chunks: List[EncodedChunk] = []
    for _ in range(n_unique):
        orig_len, off = decode_uvarint(blob, off)
        trans_len, off = decode_uvarint(blob, off)
        if off + 2 > len(blob):
            raise CorruptedArchiveError("Truncated chunk header")
        tid = blob[off]
        cid = blob[off + 1]
        off += 2
        plen, off = decode_uvarint(blob, off)
        if off + plen > len(blob):
            raise CorruptedArchiveError("Truncated chunk payload")
        payload = blob[off : off + plen]
        off += plen
        chunks.append(EncodedChunk(orig_len, trans_len, tid, cid, payload))

    n_refs, off = decode_uvarint(blob, off)
    refs: List[int] = []
    for _ in range(n_refs):
        idx, off = decode_uvarint(blob, off)
        if idx >= n_unique:
            raise CorruptedArchiveError(
                f"Chunk reference out of range: {idx} >= {n_unique}"
            )
        refs.append(idx)

    if off != len(blob):
        raise CorruptedArchiveError("Trailing unexpected bytes in archive")

    return is_dir, expected_digest, orig_stream_len, manifest_obj, chunks, refs


def compress_bytes(
    data: bytes, mode: ModeType = "balanced", filename: str = "data.bin"
) -> bytes:
    """Compress raw bytes into a self-contained .bh archive."""
    blob, _ = _pack_container(data, {"name": filename}, is_dir=False, mode=mode)
    return blob


def decompress_bytes(archive: bytes) -> bytes:
    """Decompress a single-stream .bh archive and verify its SHA-256 digest."""
    is_dir, expected_digest, orig_len, _, chunks, refs = _parse_container(archive)
    if is_dir:
        raise UnsupportedFeatureError(
            "Archive contains a directory tree; use decompress_path"
        )
    decoded_unique = [decompress_chunk(ch) for ch in chunks]
    out = bytearray()
    for idx in refs:
        out.extend(decoded_unique[idx])
    raw = bytes(out)
    if len(raw) != orig_len:
        raise CorruptedArchiveError(f"Stream length mismatch: {len(raw)} != {orig_len}")
    if hashlib.sha256(raw).digest() != expected_digest:
        raise IntegrityCheckError(
            "SHA-256 verification failed: archive payload corrupted"
        )
    return raw


def inspect_archive(archive: bytes) -> ArchiveStats:
    """Inspect .bh archive metadata, pipelines, and deduplication stats without extracting."""
    is_dir, expected_digest, orig_len, manifest_obj, chunks, refs = _parse_container(
        archive
    )
    pipelines: Dict[str, int] = {}
    unique_raw_bytes = 0
    for ch in chunks:
        unique_raw_bytes += ch.orig_len
        label = describe_pipeline(ch.transform_id, ch.codec_id)
        pipelines[label] = pipelines.get(label, 0) + 1

    dedup_saved = max(0, orig_len - unique_raw_bytes)
    comp = len(archive)
    ratio = (orig_len / comp) if comp > 0 else 1.0
    saved_pct = ((orig_len - comp) / orig_len * 100.0) if orig_len > 0 else 0.0
    file_count = len(manifest_obj.get("files", [])) if is_dir else 1

    return ArchiveStats(
        original_bytes=orig_len,
        compressed_bytes=comp,
        ratio=ratio,
        space_saved_pct=saved_pct,
        is_dir=is_dir,
        file_count=file_count,
        total_chunks=len(refs),
        unique_chunks=len(chunks),
        dedup_saved_bytes=dedup_saved,
        pipelines=pipelines,
        sha256_hex=expected_digest.hex(),
    )


def compress_path(src: Path, dst: Path, mode: ModeType = "balanced") -> ArchiveStats:
    """Compress a file or directory tree into `dst` (.bh archive)."""
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        raise FileNotFoundError(f"Source path not found: {src}")

    if src.is_file():
        data = src.read_bytes()
        blob, stats = _pack_container(data, {"name": src.name}, is_dir=False, mode=mode)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        return stats

    if src.is_dir():
        files_meta: List[Tuple[str, Path, int]] = []
        empty_dirs: List[str] = []
        for root, dirs, files in os.walk(src):
            root_path = Path(root)
            dirs.sort()
            files.sort()
            if not dirs and not files and root_path != src:
                empty_dirs.append(root_path.relative_to(src).as_posix())
            for fname in files:
                fpath = root_path / fname
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                rel = fpath.relative_to(src).as_posix()
                ext = fpath.suffix.lower()
                group = _EXT_GROUPS.get(ext, "99_other")
                files_meta.append((group, fpath, fpath.stat().st_size))

        # Type-aware solid ordering: group similar file extensions together
        files_meta.sort(key=lambda item: (item[0], item[1].relative_to(src).as_posix()))

        stream = bytearray()
        manifest_files: List[List] = []
        for _, fpath, _ in files_meta:
            raw = fpath.read_bytes()
            rel = fpath.relative_to(src).as_posix()
            manifest_files.append([rel, len(raw)])
            stream.extend(raw)

        manifest_obj = {
            "root": src.name,
            "files": manifest_files,
            "empty_dirs": empty_dirs,
        }
        blob, stats = _pack_container(
            bytes(stream), manifest_obj, is_dir=True, mode=mode
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        return stats

    raise UnsupportedFeatureError(f"Unsupported path type: {src}")


def _safe_join(base: Path, rel_posix: str) -> Path:
    if not rel_posix or rel_posix.startswith("/") or "\\" in rel_posix:
        raise CorruptedArchiveError(f"Unsafe archive path: {rel_posix!r}")
    parts = rel_posix.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise CorruptedArchiveError(f"Unsafe archive path traversal: {rel_posix!r}")
    base_resolved = base.resolve()
    target = (base_resolved / rel_posix).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise CorruptedArchiveError(f"Path escapes target directory: {rel_posix!r}")
    return target


def decompress_path(src: Path, dst: Path) -> ArchiveStats:
    """Decompress a .bh archive to file or directory `dst` with SHA-256 & path-safety checks."""
    src = Path(src)
    dst = Path(dst)
    blob = src.read_bytes()
    is_dir, expected_digest, orig_len, manifest_obj, chunks, refs = _parse_container(
        blob
    )

    decoded_unique = [decompress_chunk(ch) for ch in chunks]
    stream_buf = bytearray()
    for idx in refs:
        stream_buf.extend(decoded_unique[idx])
    raw = bytes(stream_buf)
    if len(raw) != orig_len:
        raise CorruptedArchiveError(f"Stream length mismatch: {len(raw)} != {orig_len}")
    if hashlib.sha256(raw).digest() != expected_digest:
        raise IntegrityCheckError("SHA-256 verification failed: archive corrupted")

    if not is_dir:
        if dst.is_dir():
            target = _safe_join(dst, manifest_obj.get("name", "data.bin"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
    else:
        dst.mkdir(parents=True, exist_ok=True)
        for d_rel in manifest_obj.get("empty_dirs", []):
            _safe_join(dst, d_rel).mkdir(parents=True, exist_ok=True)
        offset = 0
        for rel, flen in manifest_obj.get("files", []):
            target = _safe_join(dst, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if offset + flen > len(raw):
                raise CorruptedArchiveError("Manifest file size exceeds decoded stream")
            target.write_bytes(raw[offset : offset + flen])
            offset += flen
        if offset != len(raw):
            raise CorruptedArchiveError("Decoded stream has unconsumed trailing bytes")

    return inspect_archive(blob)
