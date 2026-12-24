"""Which district of Kerala a place is in: by name, or by position (GPS).

A position is matched to the nearest known town, so near a border it can be the
neighbouring district; the reply names the town so the person can see that.
Positions are not stored.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

from app.cost.scrape import DISTRICTS

MAX_KM = 45
OLD_NAMES = {"trivandrum": "TVM", "calicut": "KZH", "cochin": "EKM", "trichur": "TSR", "palghat": "PKD", "alleppey": "ALP",
             "quilon": "KLM", "cannanore": "KNR", "kasargod": "KSD", "kasaragode": "KSD", "wynad": "WYD", "sultan bathery": "WYD",
             "tellicherry": "KNR", "badagara": "KZH", "kakkanad": "EKM", "technopark": "TVM", "kazhakkoottam": "TVM"}


@lru_cache
def _towns() -> list[tuple[str, str, float, float]]:
    data = json.loads(Path(__file__).with_name("places.json").read_text("utf-8"))
    return [tuple(p) for p in data["places"]]


@lru_cache
def _names() -> dict[str, tuple[str, str | None]]:
    """lower case name: (district, town or None for the district itself)"""
    names = {name.lower(): (d, name) for name, d, _, _ in _towns() if d}
    names |= {k: (d, k.title()) for k, d in OLD_NAMES.items()}
    names |= {name.lower(): (d, None) for d, name in DISTRICTS.items()}
    return names


def by_name(text: str) -> tuple[str, str | None] | None:
    """The first place in Kerala named in the text; longer names win."""
    for name in sorted(_names(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", text.lower()):
            return _names()[name]
    return None


def by_position(lat: float, lon: float) -> tuple[str | None, str | None]:
    """(district, nearest town); no district outside Kerala, no town far away."""
    def km(town) -> float:
        return math.hypot((town[2] - lat) * 110.6, (town[3] - lon) * 111.3 * math.cos(math.radians(lat)))

    town = min(_towns(), key=km)
    return (town[1] or None, town[0]) if km(town) <= MAX_KM else (None, None)
