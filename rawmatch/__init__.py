"""RawMatch — Restore in-camera embedded preview color & HDR to full-resolution RAW photos."""

from rawmatch.pipeline import (
    SUPPORTED_RAW_EXTENSIONS,
    VALID_FORMATS,
    VALID_METHODS,
    InspectResult,
    MatchConfig,
    MatchResult,
    discover_raw_files,
    inspect_raw,
    process_batch,
    process_file,
    process_file_in_memory,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SUPPORTED_RAW_EXTENSIONS",
    "VALID_FORMATS",
    "VALID_METHODS",
    "MatchConfig",
    "MatchResult",
    "InspectResult",
    "discover_raw_files",
    "inspect_raw",
    "process_file",
    "process_file_in_memory",
    "process_batch",
]
