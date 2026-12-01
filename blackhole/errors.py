"""BlackHole custom exception hierarchy."""


class BlackHoleError(Exception):
    """Base exception for all BlackHole compression errors."""


class CorruptedArchiveError(BlackHoleError):
    """Raised when archive magic, headers, or framing are invalid."""


class IntegrityCheckError(BlackHoleError):
    """Raised when SHA-256 checksum verification fails on decompression."""


class UnsupportedFeatureError(BlackHoleError):
    """Raised when an archive uses an unknown transform, codec, or version."""
