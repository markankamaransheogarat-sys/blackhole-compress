"""Tests for .bh archive format, directory packing, security, and integrity."""

import os
from pathlib import Path
import pytest

from blackhole.archive import (
    compress_bytes,
    compress_path,
    decompress_bytes,
    decompress_path,
    inspect_archive,
)
from blackhole.errors import CorruptedArchiveError, IntegrityCheckError


@pytest.mark.parametrize("mode", ["fast", "balanced", "singularity", "cmix"])
def test_roundtrip_all_modes_on_structured_and_random(mode: str) -> None:
    structured = b"2026-12-01,node-1,42.5,OK\n" * 120
    comp = compress_bytes(structured, mode=mode)
    assert decompress_bytes(comp) == structured
    assert len(comp) < len(structured)

    noise = os.urandom(4096)
    comp_noise = compress_bytes(noise, mode=mode)
    assert decompress_bytes(comp_noise) == noise
    # Store fallback prevents runaway bloat on incompressible noise
    assert len(comp_noise) < len(noise) + 256


def test_directory_solid_pack_and_dedup(tmp_path: Path) -> None:
    src = tmp_path / "project"
    (src / "sub").mkdir(parents=True)
    (src / "empty_dir").mkdir()
    (src / "sub" / "a.json").write_text('{"k":1}\n' * 100, encoding="utf-8")
    (src / "sub" / "b.json").write_text('{"k":2}\n' * 100, encoding="utf-8")
    (src / "dup1.bin").write_bytes(b"XYZ" * 15000)
    (src / "dup2.bin").write_bytes(b"XYZ" * 15000)

    archive_path = tmp_path / "project.bh"
    stats = compress_path(src, archive_path, mode="balanced")
    assert stats.is_dir is True
    assert stats.file_count == 4
    assert stats.compressed_bytes < 4096

    out_dir = tmp_path / "restored"
    decompress_path(archive_path, out_dir)
    assert (out_dir / "empty_dir").is_dir()
    assert (out_dir / "sub" / "a.json").read_text(encoding="utf-8") == '{"k":1}\n' * 100
    assert (out_dir / "sub" / "b.json").read_text(encoding="utf-8") == '{"k":2}\n' * 100
    assert (out_dir / "dup1.bin").read_bytes() == b"XYZ" * 15000
    assert (out_dir / "dup2.bin").read_bytes() == b"XYZ" * 15000

    inspected = inspect_archive(archive_path.read_bytes())
    assert inspected.sha256_hex == stats.sha256_hex


def test_sha256_tamper_detection() -> None:
    data = b"Important ledger entry\n" * 60
    blob = bytearray(compress_bytes(data, mode="fast"))
    # Flip a bit inside the stored SHA-256 digest (bytes 5..36)
    blob[10] ^= 0xFF
    with pytest.raises(IntegrityCheckError):
        decompress_bytes(bytes(blob))


def test_invalid_magic_rejected() -> None:
    with pytest.raises(CorruptedArchiveError):
        decompress_bytes(b"NOT_A_BLACKHOLE_ARCHIVE" * 3)
