"""Assumptions about a plan that rules cannot settle: what each room is, and
which detections look wrong.

The LLM reviews a factual description of the plan (app/llm/describe.py) and
answers with room types and doubts. Its answer is validated and becomes
Assumption records:

* room types are applied on their own only to rooms nobody has named (or
  that an earlier automatic pass named), and only above `min_confidence`;
  the rest stay as suggestions;
* doubts about stairs, doors, windows and rooms are never applied on their
  own: they carry the op a person can accept with one click.

Without an LLM, simple rules make the obvious calls at low confidence
(below the default threshold, so they suggest rather than apply).
"""

from __future__ import annotations

import json
import re

from app.edits import (TYPICAL_AREA_M2, apply_ops, canonical_label, label_type,
                       opening_rooms, parse_op)
from app.llm import client as llm
from app.llm.describe import describe_plan
from app.models import Assumption, NormalizedFloorplan

SYSTEM_PROMPT = """You are an architect checking a floor plan that a computer-vision program detected from a drawing.
You get measured facts per room (area, size, doors, windows, which rooms each door opens to, sanitary fixtures, stairs)
and any labels already known (label_from says where they came from; "human" labels are certain).
1) For every room, give its most likely type, e.g. Living Room, Kitchen, Dining Room, Bedroom, Bathroom, WC, Sauna,
   Utility Room, Laundry, Closet, Storage, Dressing Room, Hallway, Entrance, Stair Hall, Office, Garage, Technical Room,
   Balcony, Terrace. Use the evidence: fixtures mean wet rooms, a long narrow room with many doors is a hallway,
   a tiny room with one door and no window is a closet or storage, the largest room with several windows is usually the living room.
   Confidence 0..1: below 0.5 when it is a guess.
2) List detections that look wrong, with a fix: a "stair" inside a bathroom or sauna is probably a bench or stove
   (fix "delete"); a "stair" filling much of a small room (under about 6 m², stair_share_of_room high) is usually
   sauna benches, and that room is then the Sauna, typically next to a bathroom/washroom (fix "delete"); an opening between two rooms marked window is probably a door (fix "door"), a door on an outside wall
   with no room behind it may be a window (fix "window"), a sliver room under 1 m² is probably a wall gap (fix "delete").
Answer JSON only:
{"rooms":[{"id":"room_0","type":"Kitchen","confidence":0.7,"reason":"short"}],
 "issues":[{"target":"stair 0","fix":"delete","confidence":0.6,"reason":"short"}]}
Targets are "room_N", "stair N" or "opening N" exactly as given. Fixes: delete, door, window, merge:room_N.
Never invent ids. Never output numbers other than confidences."""


def review_plan(fp: NormalizedFloorplan, apply: bool = True,
                min_confidence: float = 0.6) -> tuple[str, list[Assumption], list[str]]:
    """Review `fp` (in place when `apply`). Returns (source, assumptions, notes)."""
    notes: list[str] = []
    source = "rules"
    assumptions: list[Assumption] = []
    if llm.enabled():
        data = llm.complete_json(SYSTEM_PROMPT, json.dumps(describe_plan(fp), ensure_ascii=False))
        if data is not None:
            assumptions = _from_llm(data, fp)
            source = "llm"
        else:
            notes.append("The LLM was not reachable; used simple rules instead.")
    if source == "rules":
        assumptions = rule_assumptions(fp)

    if apply:
        for item in assumptions:
            if not item.op or item.confidence < min_confidence:
                continue
            if item.op.get("op") != "set_label":
                continue  # structure is a person's call
            result = apply_ops(fp, [item.op], source=item.source, strict=False)
            item.applied = result.changed > 0
            notes.extend(n for n in result.notes if not n.startswith("Kept "))
    fp.assumptions = assumptions
    return source, assumptions, notes


def _clamp(value, default=0.5) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _from_llm(data: dict, fp: NormalizedFloorplan) -> list[Assumption]:
    rooms = {room.id: room for room in fp.rooms}
    out: list[Assumption] = []
    seen: set[str] = set()
    for item in data.get("rooms") or []:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id", "")).strip()
        kind = canonical_label(str(item.get("type") or ""))
        if rid not in rooms or rid in seen or not kind or len(kind) > 40:
            continue
        seen.add(rid)
        room = rooms[rid]
        if room.label and label_type(room.label) == kind:
            continue  # agrees with what we have
        out.append(Assumption(
            target=rid, claim=kind, reason=str(item.get("reason") or "")[:200],
            confidence=_clamp(item.get("confidence")), source="llm",
            op={"op": "set_label", "room": rid, "label": kind,
                "confidence": _clamp(item.get("confidence")),
                "reason": str(item.get("reason") or "")[:200] or None},
        ))
    for item in data.get("issues") or []:
        if not isinstance(item, dict):
            continue
        op = _issue_op(str(item.get("target", "")), str(item.get("fix", "")), fp)
        if op is None:
            continue
        out.append(Assumption(
            target=str(item.get("target")).strip(), claim=_claim(op),
            reason=str(item.get("reason") or "")[:200],
            confidence=_clamp(item.get("confidence")), source="llm", op=op,
        ))
    return out


def _issue_op(target: str, fix: str, fp: NormalizedFloorplan) -> dict | None:
    target, fix = target.strip().lower(), fix.strip().lower()
    m = re.fullmatch(r"(stair|opening)\s*#?\s*(\d+)", target)
    if m:
        kind, index = m.group(1), int(m.group(2))
        items = fp.stairs if kind == "stair" else fp.openings
        if not 0 <= index < len(items):
            return None
        if kind == "stair":
            if fp.stairs[index].verified:
                return None  # a person already said it is a stair
            return {"op": "delete_stair", "stair": index} if fix == "delete" else None
        if fp.openings[index].verified:
            return None
        if fix in {"door", "window"} and fp.openings[index].kind != fix:
            return {"op": "set_opening_kind", "opening": index, "kind": fix}
        if fix == "delete":
            return {"op": "delete_opening", "opening": index}
        return None
    rooms = {room.id for room in fp.rooms}
    if target in rooms:
        if fix == "delete":
            return {"op": "delete_room", "room": target}
        m = re.fullmatch(r"merge\s*[:=]?\s*(?:with\s+)?(room_\d+)", fix)
        if m and m.group(1) in rooms and m.group(1) != target:
            return {"op": "merge_rooms", "rooms": [m.group(1), target]}
    return None


def _claim(op: dict) -> str:
    return {
        "delete_stair": "not a stair",
        "delete_opening": "not a door or window",
        "delete_room": "not a room",
        "merge_rooms": "same room as " + (op.get("rooms") or ["?"])[0],
        "set_opening_kind": f"a {op.get('kind')}",
    }.get(op["op"], op["op"])


# --- rules (no LLM) ------------------------------------------------------------

def rule_assumptions(fp: NormalizedFloorplan) -> list[Assumption]:
    """The obvious calls, at low confidence: suggestions for a person."""
    out: list[Assumption] = []
    touches = opening_rooms(fp)
    doors = {room.id: 0 for room in fp.rooms}
    windows = dict(doors)
    for opening, rooms in zip(fp.openings, touches):
        for rid in rooms:
            (doors if opening.kind == "door" else windows)[rid] += 1
    wet = {f.room_id for f in fp.fixtures if f.room_id}
    stair_rooms = {s.room_id for s in fp.stairs if s.room_id}
    unnamed = [room for room in fp.rooms if not room.label]

    def suggest(room, kind, confidence, reason):
        out.append(Assumption(
            target=room.id, claim=kind, reason=reason, confidence=confidence, source="rules",
            op={"op": "set_label", "room": room.id, "label": kind,
                "confidence": confidence, "reason": reason}))

    living_taken = any(label_type(r.label) == "Living Room" for r in fp.rooms)
    biggest = max(unnamed, key=lambda r: r.area_m2, default=None)
    for room in unnamed:
        if room.id in stair_rooms and room.area_m2 <= 20:
            suggest(room, "Stair Hall", 0.5, "holds the stair")
        elif room.area_m2 < 2.5 and doors[room.id] <= 1 and windows[room.id] == 0 and room.id not in wet:
            suggest(room, "Closet", 0.45, f"{room.area_m2:.1f} m², one door, no window")
        elif doors[room.id] >= 3 and windows[room.id] == 0 and room.area_m2 < 25:
            suggest(room, "Hallway", 0.45, f"{doors[room.id]} doors and no window")
        elif room is biggest and not living_taken and room.area_m2 >= 15 and windows[room.id] >= 1:
            suggest(room, "Living Room", 0.4, "largest room, with windows")

    wet_labels = {"Bathroom", "WC", "Sauna"}
    labels = {room.id: label_type(room.label) for room in fp.rooms}
    rooms_by_id = {room.id: room for room in fp.rooms}
    for index, stair in enumerate(fp.stairs):
        room = rooms_by_id.get(stair.room_id)
        share = _stair_share(stair, room)
        if (not stair.verified and room is not None and labels.get(room.id) not in wet_labels
                and room.area_m2 <= SAUNA_MAX_M2 and share >= 0.3):
            out.append(Assumption(
                target=f"stair {index}", claim="not a stair (sauna benches?)",
                reason=f"it fills {share:.0%} of a {room.area_m2:.1f} m² room; "
                       "evenly spaced slats in a small room are usually sauna benches",
                confidence=0.45, source="rules", op={"op": "delete_stair", "stair": index}))
            if not room.label:
                suggest(room, "Sauna", 0.4, "a small room filled with bench slats")
            continue
        if not stair.verified and labels.get(stair.room_id) in wet_labels:
            out.append(Assumption(
                target=f"stair {index}", claim="not a stair",
                reason=f"stairs rarely stand in a {labels[stair.room_id]}; likely a bench, stove or tiling",
                confidence=0.55, source="rules", op={"op": "delete_stair", "stair": index}))
    from app.mesh.builder import MeshOptions, _anchored_openings

    anchored = {id(o) for o in _anchored_openings(fp, MeshOptions())} if fp.walls else set()
    loose = set()
    for index, opening in enumerate(fp.openings):
        if fp.walls and id(opening) not in anchored and not opening.verified:
            loose.add(index)
            out.append(Assumption(
                target=f"opening {index}", claim=f"not a {opening.kind}",
                reason="no wall at its ends, so it is left out of the 3D model; "
                       "likely a door swing or line work read as a door",
                confidence=0.5, source="rules", op={"op": "delete_opening", "opening": index}))
    for index, (opening, rooms) in enumerate(zip(fp.openings, touches)):
        if index in loose:
            continue
        if opening.kind == "window" and len(rooms) == 2 and not opening.verified:
            out.append(Assumption(
                target=f"opening {index}", claim="a door",
                reason=f"it joins {rooms[0]} and {rooms[1]}; windows face outside",
                confidence=0.5, source="rules",
                op={"op": "set_opening_kind", "opening": index, "kind": "door"}))
    for room in fp.rooms:
        kind = label_type(room.label)
        span = TYPICAL_AREA_M2.get(kind or "")
        if span and room.label_source != "human" and room.area_m2 < span[0] * 0.5:
            out.append(Assumption(
                target=room.id, claim=f"too small for a {kind}",
                reason=f"{room.area_m2:.1f} m²; check the label or the scale",
                confidence=0.4, source="rules", op=None))
    return out


SAUNA_MAX_M2 = 6.0


def _stair_share(stair, room) -> float:
    """How much of its room a stair's footprint covers (0 when unknown)."""
    if room is None or room.area_m2 <= 0 or len(stair.polygon) < 3:
        return 0.0
    from shapely.geometry import Polygon

    return min(1.0, Polygon([(p.x, p.y) for p in stair.polygon]).area / room.area_m2)


def assumption_ops(assumptions, indexes: list[int]) -> list:
    """The ops behind the assumptions a person accepted (by position)."""
    ops = []
    for i in indexes:
        if 0 <= i < len(assumptions) and assumptions[i].op:
            ops.append(parse_op(assumptions[i].op))
    return ops
