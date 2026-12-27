"""What layer names and texts in a DXF mean."""

from __future__ import annotations

import re

from app.edits import ROOM_TYPES, canonical_label
from app.parsers.dxf_solid import TAG, Text

# Foundations and wall annotations: layers with "wall" in the name that hold no walls of this floor.
NOT_WALLS = ("stem", "foot", "found", "retain", "hatch", "patt", "dim", "text", "iden", "anno", "above", "below")
ROOM_WORDS = re.compile(r"\b(?:living|lounge|kitchen\w*|dining|bed(?:room)?s?|bath(?:room)?|shower|toilet|garage|hall|"
                        r"hallway|office|study|sauna|closet|pantry|utility|laundry|great room|family|porch|deck|terrace|"
                        r"balcony|entry|foyer|lobby|corridor|stairs?|storage|store|room|nook|den|patio|nursery)\b", re.I)
SHORT = {"w.i.c": "Closet", "wic": "Closet", "clo": "Closet", "cl": "Closet", "toil": "WC", "util": "Utility Room",
         "mstr. bath": "Bathroom", "mstr bath": "Bathroom", "master bath": "Bathroom", "pwdr": "WC",
         "covered porch": "Porch", "covered deck": "Terrace", "master bedroom": "Bedroom", "shower room": "Bathroom",
         "bath": "Bathroom", "util.": "Utility Room"}
NUMBERS = re.compile(r"^[\d\s.,'\"x×*+/²-]+(?:m2|m²|sq\.?\s*(?:ft|m)|mm|cm|m|ft|high|clg)?\.?$", re.I)
NOTE = re.compile(r"\b(?:and|or|the|between|for|of|see|min|max|provide|note|typ|access|above|below|wall|door|window|"
                  r"panel|attic|stud|studs|slope|beam|header)\b", re.I)
PASSING = {"Entrance", "Hallway"}          # not worth a mention when the space has a real use
ORDER = ("living", "great", "family", "dining", "kitchen")


def own_name(name: str) -> str:
    """The layer or block's own name, without the drawing it was brought in from (xref$0$NAME, xref|NAME)."""
    return re.split(r"[$|]", name)[-1]


def wall_layer_test(layers: list[str]):
    """Which layers hold this floor's walls."""
    named = [n for n in layers if "wall" in own_name(n).lower()]

    def doubtful(n):
        own = own_name(n).lower()
        return own.startswith("s-") or any(w.startswith(NOT_WALLS) for w in re.split(r"[^a-z]+", own))
    if any(not doubtful(n) for n in named):
        return lambda layer: "wall" in own_name(layer).lower() and not doubtful(layer)
    return lambda layer: "wall" in own_name(layer).lower()


def _known(text: str) -> str | None:
    """The name of a room, tidied, or None when the text does not name one."""
    raw = re.sub(r"\s+", " ", text).strip(" .,:;")
    key = re.sub(r"^\d+[- ]car\s+", "", raw.lower())
    if key in SHORT and raw == raw.upper():
        return SHORT[key]
    if len(raw.split()) > 5 or (NOTE.search(raw) and key not in ROOM_TYPES) or not (key in ROOM_TYPES or ROOM_WORDS.search(raw)):
        return None
    if raw != raw.upper() or len(raw) < 3:
        return raw if len(raw) >= 3 else canonical_label(raw)
    if key in ROOM_TYPES or re.sub(r"\s+\d+$", "", key) in ROOM_TYPES:
        return canonical_label(key)
    return raw.title()


def room_name(texts: list[Text]) -> str | None:
    """The name of the room these texts stand in; sizes, door tags and notes are not names."""
    texts = [t for t in texts if not TAG.match(t.value) and not NUMBERS.match(t.value)
             and any(c.isalpha() for c in t.value)]
    if not texts:
        return None
    names, used = [], set()
    for a in texts:                                    # MASTER over BEDROOM
        for b in texts:
            if a is b or id(a) in used or id(b) in used or not 0 < a.y - b.y <= 2.2 * max(a.height, b.height, 1e-9):
                continue
            both = f"{a.value} {b.value}"
            if abs(a.x - b.x) < 0.5 * max(a.height, b.height) * max(len(a.value), len(b.value)) \
                    and both == both.upper() and both.lower().strip(" .") in SHORT:
                names.append(SHORT[both.lower().strip(" .")])
                used |= {id(a), id(b)}
    size = {}
    for t in texts:
        name = _known(t.value) if id(t) not in used else None
        if name:
            size[name] = max(size.get(name, 0.0), t.height)
    top = max(size.values(), default=0.0)
    names += [n for n, h in size.items() if h >= 0.7 * top]    # smaller print is a note
    names = list(dict.fromkeys(names))
    names = [n for n in names if n not in PASSING] or names[:1]
    if not names:
        first = texts[0].value.splitlines()[0].strip()
        return first if len(first) <= 40 and len(first.split()) <= 4 else None
    if len(names) == 1:
        return names[0]
    rank = lambda n: next((i for i, w in enumerate(ORDER) if w in n.lower()), len(ORDER))  # noqa: E731
    names = sorted(names, key=rank)[:3]
    return ", ".join(names[:-1]) + " and " + names[-1]
