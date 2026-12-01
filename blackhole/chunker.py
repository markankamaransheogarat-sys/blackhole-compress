"""FastCDC (Gear-Hash Content-Defined Chunking) and block deduplication."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple


def _build_gear_table() -> Tuple[int, ...]:
    table = []
    state = 0x9E3779B97F4A7C15
    for _ in range(256):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        table.append(z)
    return tuple(table)


_GEAR = _build_gear_table()


@dataclass(frozen=True)
class DedupPlan:
    """Result of FastCDC chunking + content-addressed deduplication."""

    unique_chunks: List[bytes]
    chunk_indices: List[int]
    total_input_bytes: int
    dedup_saved_bytes: int


def fastcdc_split(
    data: bytes,
    min_size: int = 16 * 1024,
    avg_size: int = 64 * 1024,
    max_size: int = 256 * 1024,
) -> List[bytes]:
    """Split `data` into content-defined chunks using normalized FastCDC Gear hashing."""
    n = len(data)
    if n == 0:
        return []
    if n <= min_size:
        return [data]

    # Normalized FastCDC: stricter mask before avg_size, looser after avg_size
    bits = max(8, avg_size.bit_length() - 1)
    mask_s = (1 << (bits + 1)) - 1
    mask_l = (1 << (bits - 1)) - 1

    chunks: List[bytes] = []
    pos = 0
    gear = _GEAR
    mask64 = 0xFFFFFFFFFFFFFFFF

    while pos < n:
        remaining = n - pos
        if remaining <= min_size:
            chunks.append(data[pos:])
            break

        limit = min(remaining, max_size)
        normal = min(limit, avg_size)
        fp = 0
        i = min_size
        cut = limit

        while i < normal:
            fp = ((fp << 1) + gear[data[pos + i]]) & mask64
            if (fp & mask_s) == 0:
                cut = i + 1
                break
            i += 1
        else:
            while i < limit:
                fp = ((fp << 1) + gear[data[pos + i]]) & mask64
                if (fp & mask_l) == 0:
                    cut = i + 1
                    break
                i += 1

        chunks.append(data[pos : pos + cut])
        pos += cut

    return chunks


def deduplicate_data(
    data: bytes,
    min_size: int = 16 * 1024,
    avg_size: int = 64 * 1024,
    max_size: int = 256 * 1024,
) -> DedupPlan:
    """Chunk `data` via FastCDC and deduplicate identical blocks by SHA-256."""
    if not data:
        return DedupPlan(
            unique_chunks=[], chunk_indices=[], total_input_bytes=0, dedup_saved_bytes=0
        )

    raw_chunks = fastcdc_split(
        data, min_size=min_size, avg_size=avg_size, max_size=max_size
    )
    seen: Dict[bytes, int] = {}
    unique_chunks: List[bytes] = []
    chunk_indices: List[int] = []
    saved = 0

    for chunk in raw_chunks:
        digest = hashlib.sha256(chunk).digest()
        idx = seen.get(digest)
        if idx is None:
            idx = len(unique_chunks)
            seen[digest] = idx
            unique_chunks.append(chunk)
        else:
            saved += len(chunk)
        chunk_indices.append(idx)

    return DedupPlan(
        unique_chunks=unique_chunks,
        chunk_indices=chunk_indices,
        total_input_bytes=len(data),
        dedup_saved_bytes=saved,
    )
