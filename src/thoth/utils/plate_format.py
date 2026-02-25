"""Brazilian license plate format detection and normalization."""

import re
from enum import Enum


class PlateFormat(str, Enum):
    OLD = "old"          # ABC-1234  (pre-2018)
    MERCOSUL = "mercosul"  # ABC1D23  (2018+, letter in 5th position)
    UNKNOWN = "unknown"


# Regex patterns (applied to clean text — no separators, uppercase)
_OLD_RE = re.compile(r"^[A-Z]{3}\d{4}$")
_MERCOSUL_RE = re.compile(r"^[A-Z]{3}\d[A-Z]\d{2}$")


def detect_format(text: str) -> PlateFormat:
    """Detect Brazilian plate format from OCR text.

    Strips separators and normalizes to uppercase before matching.
    Returns PlateFormat.UNKNOWN when neither pattern matches.
    """
    clean = text.upper().strip().replace("-", "").replace(" ", "")
    if _MERCOSUL_RE.match(clean):
        return PlateFormat.MERCOSUL
    if _OLD_RE.match(clean):
        return PlateFormat.OLD
    return PlateFormat.UNKNOWN


def normalize_plate(text: str) -> str:
    """Normalize plate text: uppercase, strip whitespace and separators."""
    return text.upper().strip().replace("-", "").replace(" ", "")


def format_plate(text: str) -> str:
    """Return plate in canonical display form.

    Old format:     ABC-1234
    Mercosul format: ABC1D23  (no separator)
    Unknown:        returned normalized (uppercase, no separators)
    """
    clean = normalize_plate(text)
    fmt = detect_format(clean)
    if fmt == PlateFormat.OLD:
        return f"{clean[:3]}-{clean[3:]}"
    return clean
