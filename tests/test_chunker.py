"""Tests for FastCDC chunking and deduplication."""

from blackhole.chunker import deduplicate_data, fastcdc_split


def test_fastcdc_reconstructs_exact_input() -> None:
    block = bytes((i * 31) & 0xFF for i in range(150_000))
    chunks = fastcdc_split(block, min_size=4096, avg_size=16384, max_size=65536)
    assert len(chunks) > 2
    assert b"".join(chunks) == block


def test_dedup_collapses_identical_blocks() -> None:
    import random

    unit = random.Random(42).randbytes(60_000)
    # Repeat identical region 5 times
    payload = unit * 5
    plan = deduplicate_data(payload, min_size=4096, avg_size=12288, max_size=24576)
    assert plan.dedup_saved_bytes >= len(unit) * 3
    reconstructed = b"".join(plan.unique_chunks[idx] for idx in plan.chunk_indices)
    assert reconstructed == payload
