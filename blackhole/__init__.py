"""BlackHole multi-stage adaptive compression engine."""

from .archive import (
    ArchiveStats,
    compress_bytes,
    compress_path,
    decompress_bytes,
    decompress_path,
    inspect_archive,
)
from .cmix import (
    bwt_forward,
    bwt_inverse,
    cmix_compress,
    cmix_decompress,
    has_c_kernel,
    prank_forward,
    prank_inverse,
    prank_stats,
)
from .errors import (
    BlackHoleError,
    CorruptedArchiveError,
    IntegrityCheckError,
    UnsupportedFeatureError,
)

__version__ = "0.1.0"

__all__ = [
    "ArchiveStats",
    "BlackHoleError",
    "CorruptedArchiveError",
    "IntegrityCheckError",
    "UnsupportedFeatureError",
    "bwt_forward",
    "bwt_inverse",
    "cmix_compress",
    "cmix_decompress",
    "compress_bytes",
    "compress_path",
    "decompress_bytes",
    "decompress_path",
    "has_c_kernel",
    "inspect_archive",
]
