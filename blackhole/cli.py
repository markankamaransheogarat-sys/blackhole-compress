"""Command-line interface for BlackHole compression engine (`bh`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .archive import compress_path, decompress_path, inspect_archive
from .cmix import has_c_kernel
from .errors import BlackHoleError


def _cmd_compress(args: argparse.Namespace) -> int:
    src = Path(args.input)
    dst = Path(args.output) if args.output else Path(f"{src}.bh")
    stats = compress_path(src, dst, mode=args.mode)
    pipes = ", ".join(f"{k}({v})" for k, v in sorted(stats.pipelines.items()))
    bpb = (
        (stats.compressed_bytes * 8.0 / stats.original_bytes)
        if stats.original_bytes
        else 0.0
    )
    print(
        f"Compressed {src} -> {dst}\n"
        f"  Mode:        {args.mode} (C99 kernel: {'on' if has_c_kernel() else 'python-fallback'})\n"
        f"  Original:    {stats.original_bytes:,} bytes ({stats.file_count} file(s))\n"
        f"  Compressed:  {stats.compressed_bytes:,} bytes ({bpb:.3f} bits/byte)\n"
        f"  Ratio:       {stats.ratio:.2f}x (saved {stats.space_saved_pct:.2f}%)\n"
        f"  Chunks:      {stats.unique_chunks}/{stats.total_chunks} unique "
        f"(dedup saved {stats.dedup_saved_bytes:,} bytes)\n"
        f"  Pipelines:   {pipes}\n"
        f"  SHA-256:     {stats.sha256_hex}"
    )
    return 0


def _cmd_decompress(args: argparse.Namespace) -> int:
    src = Path(args.input)
    if args.output:
        dst = Path(args.output)
    else:
        name = src.name[:-3] if src.name.endswith(".bh") else f"{src.name}.out"
        dst = src.parent / name
    stats = decompress_path(src, dst)
    print(
        f"Decompressed {src} -> {dst}\n"
        f"  Verified:    SHA-256 {stats.sha256_hex}\n"
        f"  Restored:    {stats.original_bytes:,} bytes ({stats.file_count} file(s))"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    src = Path(args.input)
    stats = inspect_archive(src.read_bytes())
    pipes = ", ".join(f"{k}({v})" for k, v in sorted(stats.pipelines.items()))
    print(
        f"Archive: {src}\n"
        f"  Type:        {'directory' if stats.is_dir else 'file'} ({stats.file_count} file(s))\n"
        f"  Original:    {stats.original_bytes:,} bytes\n"
        f"  Compressed:  {stats.compressed_bytes:,} bytes\n"
        f"  Ratio:       {stats.ratio:.2f}x (saved {stats.space_saved_pct:.2f}%)\n"
        f"  Chunks:      {stats.unique_chunks}/{stats.total_chunks} unique "
        f"(dedup saved {stats.dedup_saved_bytes:,} bytes)\n"
        f"  Pipelines:   {pipes}\n"
        f"  SHA-256:     {stats.sha256_hex}"
    )
    return 0


def _cmd_bench(_args: argparse.Namespace) -> int:
    from benchmarks.bench import format_benchmark_report, run_benchmarks

    print(format_benchmark_report(run_benchmarks()))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve_forever

    serve_forever(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bh",
        description="BlackHole multi-stage adaptive compression engine.",
    )
    parser.add_argument(
        "--version", action="version", version=f"blackhole-compress {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser(
        "compress", aliases=["c"], help="Compress a file or directory."
    )
    p_comp.add_argument("input", help="Source file or directory.")
    p_comp.add_argument("-o", "--output", help="Output .bh archive path.")
    p_comp.add_argument(
        "-m",
        "--mode",
        choices=["fast", "balanced", "singularity", "cmix", "predict"],
        default="balanced",
        help="Compression strategy preset (default: balanced).",
    )
    p_comp.set_defaults(func=_cmd_compress)

    p_dec = sub.add_parser(
        "decompress", aliases=["d", "x"], help="Decompress a .bh archive."
    )
    p_dec.add_argument("input", help="Input .bh archive path.")
    p_dec.add_argument("-o", "--output", help="Destination file or directory.")
    p_dec.set_defaults(func=_cmd_decompress)

    p_ins = sub.add_parser(
        "inspect", aliases=["i"], help="Inspect archive metadata and pipelines."
    )
    p_ins.add_argument("input", help="Input .bh archive path.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_bench = sub.add_parser(
        "bench", help="Run built-in benchmark suite vs gzip/bzip2/lzma/zstd."
    )
    p_bench.set_defaults(func=_cmd_bench)

    p_serve = sub.add_parser(
        "serve", help="Launch mobile PWA + C99/LZMA2 boost server."
    )
    p_serve.add_argument(
        "--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)."
    )
    p_serve.add_argument(
        "--port", type=int, default=8787, help="Bind port (default: 8787)."
    )
    p_serve.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (BlackHoleError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
