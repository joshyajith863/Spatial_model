"""Parse a printed dimension string into metres (Phase 2 follow-up).

OCR returns dimension text as drawn: `12'-6"`, `6"`, `3500`, `3.5 m`, `350 cm`.
This module turns that into a real length so calibration can use the printed
number instead of asking the user to convert it by hand.

Strict on purpose: a scale taken from a misread string is worse than no scale.
Ambiguous input (`12`, `1:100`, `13.6 m²`) returns None.
"""
from __future__ import annotations

import re

# Plausible single dimensions on a building drawing.
MIN_DIMENSION_M = 0.05
MAX_DIMENSION_M = 1000.0

_FEET = re.compile(
    r"^(\d+(?:\.\d+)?)\s*(?:'|ft)\s*(?:[- ]\s*)?"
    r"(?:(\d+(?:\.\d+)?)\s*(?:(\d+)/(\d+))?\s*(?:\"|in)?)?$",
    re.IGNORECASE,
)
_INCHES = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:\"|in(?:ch(?:es)?)?)$", re.IGNORECASE)
_METRIC = re.compile(
    r"^(\d[\d.,]*)\s*(mm|cm|m|metres?|meters?|in(?:ch(?:es)?)?|ft|feet)?$",
    re.IGNORECASE,
)


def _number(raw: str) -> float | None:
    """'3,5' -> 3.5, '3,500' -> 3500, '3.5' -> 3.5."""
    if "," in raw and "." not in raw:
        head, _, tail = raw.rpartition(",")
        raw = raw.replace(",", "") if len(tail) == 3 and head.replace(",", "").isdigit() \
            else raw.replace(",", ".")
    else:
        raw = raw.replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def _clamp(value: float) -> float | None:
    return round(value, 4) if MIN_DIMENSION_M <= value <= MAX_DIMENSION_M else None


def parse_dimension_m(text: str) -> float | None:
    """Return the length in metres, or None when the string is not a dimension."""
    raw = (str(text).strip().lower()
           .replace("’", "'").replace("′", "'")
           .replace("”", '"').replace("″", '"'))
    if not raw or ":" in raw or "²" in raw or "m2" in raw or "sq" in raw:
        return None

    match = _FEET.match(raw)
    if match:
        inches = float(match.group(2) or 0.0)
        if match.group(3):
            inches += float(match.group(3)) / float(match.group(4))
        return _clamp(float(match.group(1)) * 0.3048 + inches * 0.0254)

    match = _INCHES.match(raw)
    if match:
        return _clamp(float(match.group(1)) * 0.0254)

    match = _METRIC.match(raw)
    if not match:
        return None
    value = _number(match.group(1))
    if value is None:
        return None

    unit = (match.group(2) or "").lower()
    if unit == "mm":
        value /= 1000.0
    elif unit == "cm":
        value /= 100.0
    elif unit in ("in", "inch", "inches"):
        value *= 0.0254
    elif unit in ("ft", "feet"):
        value *= 0.3048
    elif unit not in ("m", "metre", "metres", "meter", "meters"):
        # No unit printed. On architectural plans that means millimetres.
        if value >= 100:
            value /= 1000.0
        elif "." not in raw:
            return None  # "12" could be 12 m or 12 in: refuse to guess
    return _clamp(value)
