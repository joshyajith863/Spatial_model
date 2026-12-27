"""Edit operations on a NormalizedFloorplan: one code path for every source.

A person's structured edit, a correction typed in plain words, and a
suggestion from the LLM reviewer all become the same small ops, which are
validated against the plan and applied by deterministic code here. The LLM
never touches geometry: a merge unions the polygons with Shapely, areas are
summed from the detected rooms, and so on.

Rules that keep it "organic" without letting it drift:

* A person always wins. Automatic sources ("llm", "rules") never rename a
  room a person named, and never delete or merge anything on their own.
* People make mistakes too. Room references tolerate typos ("bathrom"),
  numbers ("room 3", "3") and labels; a label that looks unlikely for the
  room (a 1 m² "Bedroom") is applied but answered with a note, not refused.
* A batch is all-or-nothing: it is applied to a copy and only swapped in
  when every op worked, so a bad op cannot half-apply.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter

from app.models import NormalizedFloorplan, Point, Room

Source = Literal["human", "llm", "rules"]


# --- ops ---------------------------------------------------------------------

class SetLabel(BaseModel):
    op: Literal["set_label"] = "set_label"
    room: str
    label: str
    confidence: float | None = None
    reason: str | None = None


class DeleteRoom(BaseModel):
    op: Literal["delete_room"] = "delete_room"
    room: str


class MergeRooms(BaseModel):
    op: Literal["merge_rooms"] = "merge_rooms"
    rooms: list[str] = Field(min_length=2)
    label: str | None = None


class DeleteOpening(BaseModel):
    op: Literal["delete_opening"] = "delete_opening"
    opening: int


class SetOpeningKind(BaseModel):
    op: Literal["set_opening_kind"] = "set_opening_kind"
    opening: int
    kind: Literal["door", "window"]


class DeleteStair(BaseModel):
    op: Literal["delete_stair"] = "delete_stair"
    stair: int


class ConfirmStair(BaseModel):
    op: Literal["confirm_stair"] = "confirm_stair"
    stair: int


class DeleteCabinet(BaseModel):
    op: Literal["delete_cabinet"] = "delete_cabinet"
    cabinet: int


class MarkExit(BaseModel):
    op: Literal["mark_exit"] = "mark_exit"
    room: str
    exit: bool = True


class SwapRooms(BaseModel):
    """Exchange two rooms' uses (names): the walls stay where they are."""
    op: Literal["swap_rooms"] = "swap_rooms"
    rooms: list[str] = Field(min_length=2, max_length=2)


class XY(BaseModel):
    x: float
    y: float


class AddOpening(BaseModel):
    """A new door or window across a wall, from `start` to `end` (metres)."""
    op: Literal["add_opening"] = "add_opening"
    kind: Literal["door", "window"]
    start: XY
    end: XY
    wall_index: int | None = None


EditOp = Annotated[
    Union[SetLabel, DeleteRoom, MergeRooms, DeleteOpening, SetOpeningKind,
          DeleteStair, ConfirmStair, DeleteCabinet, MarkExit, SwapRooms, AddOpening],
    Field(discriminator="op"),
]
_OPS = TypeAdapter(list[EditOp])
_OP = TypeAdapter(EditOp)

# Automatic sources may only name things; structure is a person's call.
AUTO_ALLOWED = {"set_label"}


def parse_ops(raw: list[dict]) -> list:
    return _OPS.validate_python(raw)


def parse_op(raw: dict):
    return _OP.validate_python(raw)


class EditError(ValueError):
    """An op that cannot apply to this plan (unknown room, bad index, ...)."""


@dataclass
class EditResult:
    messages: list[str] = field(default_factory=list)  # what changed
    notes: list[str] = field(default_factory=list)     # doubts, skips, hints
    changed: int = 0
    added_openings: list = field(default_factory=list)  # appended after the batch


# --- names -------------------------------------------------------------------

# Canonical room types. Keys are lower-case words people (and models) use.
ROOM_TYPES = {
    "living room": "Living Room", "living": "Living Room", "lounge": "Living Room",
    "sitting room": "Living Room", "family room": "Living Room",
    "great room": "Living Room",
    "kitchen": "Kitchen", "kitchenette": "Kitchenette",
    "dining room": "Dining Room", "dining": "Dining Room",
    "bedroom": "Bedroom", "master bedroom": "Bedroom", "guest room": "Bedroom",
    "bathroom": "Bathroom", "bath": "Bathroom", "washroom": "Bathroom",
    "shower": "Bathroom", "shower room": "Bathroom", "ensuite": "Bathroom",
    "wc": "WC", "toilet": "WC", "lavatory": "WC", "loo": "WC", "restroom": "WC",
    "powder room": "WC",
    "sauna": "Sauna", "steam room": "Sauna",
    "utility room": "Utility Room", "utility": "Utility Room",
    "laundry": "Laundry", "laundry room": "Laundry",
    "closet": "Closet", "wardrobe": "Closet", "walk-in closet": "Closet",
    "storage": "Storage", "store": "Storage", "storeroom": "Storage", "pantry": "Pantry",
    "dressing room": "Dressing Room",
    "hallway": "Hallway", "hall": "Hallway", "corridor": "Hallway", "passage": "Hallway",
    "entrance": "Entrance", "entry": "Entrance", "foyer": "Entrance", "lobby": "Entrance",
    "vestibule": "Entrance", "porch": "Porch",
    "stair hall": "Stair Hall", "staircase": "Stair Hall", "stairwell": "Stair Hall",
    "office": "Office", "study": "Office", "library": "Library",
    "garage": "Garage", "carport": "Carport",
    "balcony": "Balcony", "terrace": "Terrace", "patio": "Terrace", "deck": "Terrace",
    "technical room": "Technical Room", "boiler room": "Technical Room",
    "plant room": "Technical Room", "mechanical room": "Technical Room",
    "workshop": "Workshop", "gym": "Gym", "playroom": "Playroom",
    # Finnish plan abbreviations (OCR'd from Finnish drawings)
    "mh": "Bedroom", "makuuhuone": "Bedroom", "oh": "Living Room", "olohuone": "Living Room",
    "k": "Kitchen", "keittiö": "Kitchen", "keittio": "Kitchen", "rt": "Kitchen",
    "et": "Entrance", "eteinen": "Entrance", "tk": "Entrance", "tuulikaappi": "Entrance",
    "vh": "Dressing Room", "vaatehuone": "Dressing Room", "pesuh": "Bathroom", "ph": "Bathroom",
    "kph": "Bathroom", "kylpyhuone": "Bathroom", "s": "Sauna", "sauna": "Sauna",
    "th": "Office", "työhuone": "Office", "kh": "Utility Room", "kodinhoitohuone": "Utility Room",
    "katt.h": "Technical Room", "kattilahuone": "Technical Room", "tekn": "Technical Room",
    "var": "Storage", "varasto": "Storage", "autovaja": "Garage", "at": "Garage", "autotalli": "Garage",
    "kesät": "Terrace", "syyst": "Terrace", "tupak": "Living Room and Kitchen",
    "kuisti": "Porch", "terassi": "Terrace", "parveke": "Balcony", "ruok": "Dining Room",
    "nursery": "Bedroom", "kids room": "Bedroom", "children's room": "Bedroom",
}

# Typical floor areas (m²). Outside the range earns a note, never a refusal.
TYPICAL_AREA_M2 = {
    "WC": (0.7, 5.0), "Bathroom": (1.8, 18.0), "Sauna": (1.5, 12.0),
    "Closet": (0.3, 8.0), "Storage": (0.3, 20.0), "Pantry": (0.5, 8.0),
    "Bedroom": (5.0, 45.0), "Kitchen": (3.0, 45.0), "Kitchenette": (1.5, 15.0),
    "Living Room": (9.0, 120.0), "Dining Room": (6.0, 60.0),
    "Hallway": (1.0, 40.0), "Entrance": (1.0, 30.0), "Office": (4.0, 40.0),
    "Garage": (10.0, 80.0), "Dressing Room": (1.0, 15.0),
}


def canonical_label(text: str) -> str:
    """'the toilet' -> 'WC', 'master bedroom' -> 'Bedroom', 'den' -> 'Den'."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip(" .,:;!?'\"").strip()
    cleaned = re.sub(r"^(?:the|a|an|my|our|actually|really|just)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+(?:room)$", " room", cleaned, flags=re.I)
    key = cleaned.lower()
    if key in ROOM_TYPES:
        return ROOM_TYPES[key]
    number = re.match(r"^(.*?)\s+(\d+)$", key)  # "bedroom 2" keeps its number
    if number and number.group(1) in ROOM_TYPES:
        return f"{ROOM_TYPES[number.group(1)]} {number.group(2)}"
    if not cleaned:
        return cleaned
    close = difflib.get_close_matches(key, list(ROOM_TYPES), n=1, cutoff=0.85)
    if close and len(key) >= 4:  # "bedrom", "bathrom", "kitchn"
        return ROOM_TYPES[close[0]]
    return cleaned if any(ch.isupper() for ch in cleaned[1:]) else cleaned[:1].upper() + cleaned[1:]


def label_type(label: str | None) -> str | None:
    """'Bathroom 2' -> 'Bathroom', 'Living Room and Kitchen' -> 'Living Room'. A room that is
    several things at once is a living room if that is one of them, else the first."""
    if not label:
        return None
    parts = [re.sub(r"\s+\d+$", "", p.strip()) for p in re.split(r"\s+(?:and|with)\s+|\s*[,/&]\s*", label, flags=re.I) if p.strip()]
    kinds = [ROOM_TYPES.get(p.lower(), p) for p in parts]
    return "Living Room" if "Living Room" in kinds else (kinds or [label])[0]


# --- references --------------------------------------------------------------

def resolve_room(fp: NormalizedFloorplan, ref: str) -> str:
    """Room id from what a person (or model) wrote: an id, a number, a label,
    a unique part of a label, or a near-miss spelling of one."""
    rooms = fp.rooms
    raw = str(ref).strip()
    needle = re.sub(r"^(?:the|a|an)\s+", "", raw.lower()).strip(" .,'\"")
    ids = {room.id.lower(): room.id for room in rooms}
    if needle in ids:
        return ids[needle]
    number = re.fullmatch(r"(?:room|rm|#)?\s*[_#-]?\s*(\d+)", needle)
    if number and f"room_{number.group(1)}" in ids:
        return ids[f"room_{number.group(1)}"]

    # An id that an earlier merge folded into another room.
    gone = needle if needle.startswith("room_") else (f"room_{number.group(1)}" if number else None)
    if gone:
        for correction in reversed(fp.corrections):
            for op in correction.ops:
                if op.get("op") == "merge_rooms" and gone in op.get("rooms", [])[1:]:
                    survivor = op["rooms"][0]
                    if survivor.lower() in ids:
                        return ids[survivor.lower()]

    labelled = [(room.id, room.label.lower()) for room in rooms if room.label]
    exact = [rid for rid, label in labelled if label == needle]
    if len(exact) == 1:
        return exact[0]
    canon = canonical_label(needle).lower()
    exact = [rid for rid, label in labelled if label == canon]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise EditError(f"'{ref}' could be {', '.join(exact)}; say which (e.g. {exact[0]}).")

    partial = [rid for rid, label in labelled if needle and (needle in label or canon in label)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise EditError(f"'{ref}' could be {', '.join(partial)}; say which (e.g. {partial[0]}).")

    # Typos: the closest label, if it is close enough.
    names = {label: rid for rid, label in labelled}
    close = difflib.get_close_matches(needle, list(names), n=2, cutoff=0.75)
    if len(close) == 1 or (close and difflib.SequenceMatcher(None, needle, close[0]).ratio() >= 0.9):
        return names[close[0]]
    known = ", ".join(f"{r.id} ({r.label})" if r.label else r.id for r in rooms) or "none"
    raise EditError(f"No room matches '{ref}'. Rooms: {known}.")


def _shape(room: Room):
    from shapely.geometry import Polygon

    poly = Polygon([(p.x, p.y) for p in room.polygon])
    return poly if poly.is_valid else poly.buffer(0)


PROBE_M = (0.2, 0.35, 0.5, 0.7, 0.9, 1.1, 1.3)  # door swings are cut out of rooms read from an image


def opening_rooms(fp: NormalizedFloorplan, reach_m: float = 0.45) -> list[list[str]]:
    """For each opening, the rooms it touches (a door joins two, a window one): what is found
    first on either side of it. Only when there is nothing, the nearest rooms within reach."""
    from shapely.geometry import LineString
    from shapely.geometry import Point as At

    shapes = [(room.id, _shape(room)) for room in fp.rooms if len(room.polygon) >= 3]
    out = []
    for opening in fp.openings:
        line = LineString([(opening.start.x, opening.start.y), (opening.end.x, opening.end.y)])
        (ax, ay), (bx, by) = line.coords
        size = math.hypot(bx - ax, by - ay) or 1.0
        close = [(rid, poly) for rid, poly in shapes if not poly.is_empty and poly.distance(line) <= PROBE_M[-1]]
        sides: list[str] = []
        for sign in (1, -1):
            for d in PROBE_M:
                at = At((ax + bx) / 2 - sign * (by - ay) / size * d, (ay + by) / 2 + sign * (bx - ax) / size * d)
                hit = next((rid for rid, poly in close if poly.contains(at)), None)
                if hit:
                    sides += [hit] if hit not in sides else []
                    break
        if sides:
            out.append(sides)
            continue
        near = sorted(((poly.distance(line), rid) for rid, poly in shapes
                       if not poly.is_empty and poly.distance(line) <= reach_m))
        out.append([rid for _, rid in near[:2]])
    return out


# --- apply -------------------------------------------------------------------

def apply_ops(fp: NormalizedFloorplan, ops: list, source: Source = "human",
              strict: bool = True) -> EditResult:
    """Apply `ops` to `fp` in place, all or nothing.

    Opening and stair numbers refer to the plan as it was before the batch, so
    "delete opening 3 and opening 5" means what it says. With strict=False an
    op that fails is skipped with a note instead of failing the batch (used for
    automatic suggestions, where one bad guess should not sink the rest).
    """
    work = fp.model_copy(deep=True)
    result = EditResult()
    aliases: dict[str, str] = {}  # merged-away id -> surviving id
    drop_openings: set[int] = set()
    drop_stairs: set[int] = set()
    drop_cabinets: set[int] = set()

    def room_id(ref: str) -> str:
        rid = resolve_room(work, aliases.get(ref, ref)) if ref not in aliases else aliases[ref]
        return aliases.get(rid, rid)

    for op in ops:
        if isinstance(op, dict):
            op = parse_op(op)
        if source != "human" and op.op not in AUTO_ALLOWED:
            result.notes.append(f"Left for a person to decide: {describe_op(op)}.")
            continue
        try:
            _apply_one(work, op, source, result, room_id, aliases, drop_openings, drop_stairs,
                       drop_cabinets)
        except EditError as exc:
            if strict:
                raise
            result.notes.append(f"Skipped {describe_op(op)}: {exc}")

    if drop_openings:
        work.openings = [o for i, o in enumerate(work.openings) if i not in drop_openings]
    work.openings.extend(result.added_openings)
    if drop_stairs:
        work.stairs = [s for i, s in enumerate(work.stairs) if i not in drop_stairs]
    if drop_cabinets:
        work.cabinets = [c for i, c in enumerate(work.cabinets) if i not in drop_cabinets]

    for name in NormalizedFloorplan.model_fields:
        setattr(fp, name, getattr(work, name))
    return result


def _apply_one(fp, op, source, result, room_id, aliases, drop_openings, drop_stairs,
               drop_cabinets=None):
    rooms = {room.id: room for room in fp.rooms}

    if op.op == "set_label":
        rid = room_id(op.room)
        room = rooms[rid]
        label = canonical_label(op.label)
        if not label:
            raise EditError("an empty name")
        if source != "human":
            if room.label_source in {"human", "drawing", "ocr"}:
                result.notes.append(
                    f"Kept {rid} as '{room.label}' ({room.label_source}); "
                    f"{source} thought '{label}'.")
                return
            taken = {r.label for r in fp.rooms if r.label and r.id != rid}
            base, n = label, 1
            while label in taken:
                n += 1
                label = f"{base} {n}"
        else:
            # A person's name takes precedence: a machine-given duplicate moves
            # aside ("Bedroom" -> "Bedroom 2"); another person-given one stays.
            taken = {r.label for r in fp.rooms if r.label and r.id != rid}
            for other in fp.rooms:
                if other.id == rid or other.label != label:
                    continue
                if other.label_source in {"llm", "rules", "fixtures"}:
                    n = 2
                    while f"{label} {n}" in taken or f"{label} {n}" == label:
                        n += 1
                    other.label = f"{label} {n}"
                    taken.add(other.label)
                    result.notes.append(f"{other.id} was also '{label}' (assumed); "
                                        f"it is now '{other.label}'.")
                else:
                    result.notes.append(
                        f"{other.id} is also called '{label}'; asking by name "
                        f"will need the id.")
        old = room.label
        room.label = label
        room.label_source = source
        room.label_confidence = 1.0 if source == "human" else op.confidence
        room.label_reason = "set by a person" if source == "human" else op.reason
        result.changed += 1
        result.messages.append(f"{rid}: {old or 'unnamed'} -> {label}")
        _area_note(room, result)

    elif op.op == "delete_room":
        rid = room_id(op.room)
        fp.rooms = [r for r in fp.rooms if r.id != rid]
        fp.exits = [e for e in fp.exits if e != rid]
        for stair in fp.stairs:
            if stair.room_id == rid:
                stair.room_id = None
        for fixture in [*fp.fixtures, *fp.cabinets]:
            if fixture.room_id == rid:
                fixture.room_id = None
        result.changed += 1
        result.messages.append(f"deleted {rid}")

    elif op.op == "merge_rooms":
        ids = list(dict.fromkeys(room_id(ref) for ref in op.rooms))
        if len(ids) < 2:
            raise EditError("a merge needs two different rooms")
        keep = rooms[ids[0]]
        merged = _merge_polygon(fp, [rooms[i] for i in ids])
        keep.polygon = merged
        keep.area_m2 = round(sum(rooms[i].area_m2 for i in ids), 3)
        if op.label:
            keep.label = canonical_label(op.label)
            keep.label_source, keep.label_confidence = source, 1.0 if source == "human" else None
            keep.label_reason = "set by a person" if source == "human" else None
        elif not keep.label:
            donor = next((rooms[i] for i in ids[1:] if rooms[i].label), None)
            if donor:
                keep.label, keep.label_source = donor.label, donor.label_source
        gone = set(ids[1:])
        fp.rooms = [r for r in fp.rooms if r.id not in gone]
        for old in gone:
            aliases[old] = keep.id
        fp.exits = list(dict.fromkeys(keep.id if e in gone else e for e in fp.exits))
        for item in [*fp.stairs, *fp.fixtures, *fp.cabinets]:
            if item.room_id in gone:
                item.room_id = keep.id
        result.changed += 1
        result.messages.append(
            f"merged {', '.join(ids)} into {keep.id}"
            + (f" ({keep.label})" if keep.label else "")
            + f", {keep.area_m2:.1f} m²")
        _area_note(keep, result)
        result.notes.append("The walls between the merged rooms are still drawn; "
                            "the plan shows them, the room list now does not.")

    elif op.op in {"delete_opening", "set_opening_kind"}:
        index = op.opening
        if not 0 <= index < len(fp.openings):
            raise EditError(f"there is no opening {index} (the plan has "
                            f"{len(fp.openings)}, numbered from 0)")
        opening = fp.openings[index]
        if op.op == "delete_opening":
            drop_openings.add(index)
            result.messages.append(f"removed opening {index} ({opening.kind})")
        else:
            if opening.kind == op.kind:
                result.notes.append(f"opening {index} is already a {op.kind}.")
            result.messages.append(f"opening {index}: {opening.kind} -> {op.kind}")
            opening.kind = op.kind
            opening.verified = True
        result.changed += 1

    elif op.op in {"delete_stair", "confirm_stair"}:
        index = op.stair
        if not 0 <= index < len(fp.stairs):
            raise EditError(f"there is no stair {index} (the plan has "
                            f"{len(fp.stairs)}, numbered from 0)")
        if op.op == "delete_stair":
            drop_stairs.add(index)
            result.messages.append(f"removed stair {index}")
        else:
            fp.stairs[index].verified = True
            fp.stairs[index].confidence = 1.0
            result.messages.append(f"confirmed stair {index}")
        result.changed += 1

    elif op.op == "delete_cabinet":
        index = op.cabinet
        if not 0 <= index < len(fp.cabinets):
            raise EditError(f"there is no wardrobe {index} (the plan has "
                            f"{len(fp.cabinets)}, numbered from 0)")
        drop_cabinets.add(index)
        result.messages.append(f"removed wardrobe {index}")
        result.changed += 1

    elif op.op == "swap_rooms":
        a, b = (room_id(r) for r in op.rooms)
        if a == b:
            raise EditError(f"swapping {a} with itself")
        ra, rb = rooms[a], rooms[b]
        fields = ("label", "label_source", "label_confidence", "label_reason")
        va, vb = [getattr(ra, f) for f in fields], [getattr(rb, f) for f in fields]
        for f, x, y in zip(fields, va, vb):
            setattr(ra, f, y)
            setattr(rb, f, x)
        for room in (ra, rb):
            if room.label:
                room.label_source = "human"
        result.messages.append(f"{a} is now {ra.label or 'unnamed'} and {b} is now {rb.label or 'unnamed'}")
        result.changed += 1

    elif op.op == "add_opening":
        from app.models import Opening

        width = ((op.end.x - op.start.x) ** 2 + (op.end.y - op.start.y) ** 2) ** 0.5
        if not 0.4 <= width <= 4.0:
            raise EditError(f"a {width:.2f} m {op.kind} (0.4 to 4 m expected)")
        if op.wall_index is not None and not 0 <= op.wall_index < len(fp.walls):
            raise EditError(f"there is no wall {op.wall_index}")
        result.added_openings.append(Opening(
            kind=op.kind, start=Point(x=op.start.x, y=op.start.y), end=Point(x=op.end.x, y=op.end.y),
            width_m=round(width, 3), wall_index=op.wall_index, confidence=1.0, verified=True))
        result.messages.append(f"added a {width:.2f} m {op.kind}")
        result.changed += 1

    elif op.op == "mark_exit":
        rid = room_id(op.room)
        if op.exit and rid not in fp.exits:
            fp.exits.append(rid)
            result.messages.append(f"{rid} is an exit")
        elif not op.exit and rid in fp.exits:
            fp.exits.remove(rid)
            result.messages.append(f"{rid} is no longer an exit")
        result.changed += 1


def _merge_polygon(fp: NormalizedFloorplan, rooms: list[Room]) -> list[Point]:
    """Union of the rooms, bridging the wall between them; refuses rooms that
    do not touch (merging across the house is almost always a slip)."""
    from shapely.geometry import MultiPolygon
    from shapely.ops import unary_union

    thick = max((w.thickness_m or 0.0 for w in fp.walls), default=0.0) or 0.25
    close = min(max(thick, 0.15), 0.5) / 2 + 0.05
    shapes = [_shape(room) for room in rooms]
    union = unary_union([s.buffer(close, join_style=2) for s in shapes]).buffer(-close, join_style=2)
    if isinstance(union, MultiPolygon):
        parts = sorted(union.geoms, key=lambda g: -g.area)
        if parts[1].area > 0.05 * parts[0].area:
            far = [r.id for r, s in zip(rooms, shapes) if not parts[0].intersects(s)]
            raise EditError(f"{', '.join(far) or 'those rooms'} not next to the others, "
                            "so they cannot be one room")
        union = parts[0]
    union = union.simplify(0.02)
    return [Point(x=round(x, 4), y=round(y, 4)) for x, y in union.exterior.coords[:-1]]


def _area_note(room: Room, result: EditResult) -> None:
    kind = label_type(room.label)
    span = TYPICAL_AREA_M2.get(kind or "")
    if not span:
        return
    lo, hi = span
    if room.area_m2 < lo * 0.7:
        result.notes.append(
            f"{room.id} is {room.area_m2:.1f} m², small for a {kind} (usually "
            f"{lo:g} m² or more). Kept it; if the room is wrong, merge it or "
            "check the scale.")
    elif room.area_m2 > hi * 1.4:
        result.notes.append(
            f"{room.id} is {room.area_m2:.1f} m², large for a {kind} (usually up "
            f"to {hi:g} m²). Kept it; it may be two rooms the detector joined.")


def describe_op(op) -> str:
    if isinstance(op, dict):
        op = parse_op(op)
    return {
        "set_label": lambda: f"name {op.room} '{op.label}'",
        "delete_room": lambda: f"delete {op.room}",
        "merge_rooms": lambda: f"merge {', '.join(op.rooms)}" + (f" as '{op.label}'" if op.label else ""),
        "delete_opening": lambda: f"remove opening {op.opening}",
        "set_opening_kind": lambda: f"make opening {op.opening} a {op.kind}",
        "delete_stair": lambda: f"remove stair {op.stair}",
        "confirm_stair": lambda: f"confirm stair {op.stair}",
        "delete_cabinet": lambda: f"remove wardrobe {op.cabinet}",
        "mark_exit": lambda: f"{'mark' if op.exit else 'unmark'} {op.room} as an exit",
        "swap_rooms": lambda: f"swap the uses of {op.rooms[0]} and {op.rooms[1]}",
        "add_opening": lambda: f"add a {op.kind} at ({(op.start.x + op.end.x) / 2:.1f}, "
                               f"{(op.start.y + op.end.y) / 2:.1f})",
    }[op.op]()
