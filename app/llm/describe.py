"""A compact, factual description of a plan for the LLM.

Everything here is measured by the parsers; the LLM reads it and judges, it
never has to compute anything. Kept small so a 3B model can hold it.
"""

from __future__ import annotations

import math

from app.edits import _shape, opening_rooms
from app.models import NormalizedFloorplan


def describe_plan(fp: NormalizedFloorplan) -> dict:
    touches = opening_rooms(fp)
    doors: dict[str, int] = {}
    windows: dict[str, int] = {}
    neighbours: dict[str, set[str]] = {}
    for opening, rooms in zip(fp.openings, touches):
        for rid in rooms:
            bucket = doors if opening.kind == "door" else windows
            bucket[rid] = bucket.get(rid, 0) + 1
        if opening.kind == "door" and len(rooms) == 2:
            a, b = rooms
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)

    fixtures: dict[str, dict[str, int]] = {}
    for fixture in fp.fixtures:
        if fixture.room_id:
            name = "toilet_or_basin" if fixture.kind == "round" else "bathtub"
            counts = fixtures.setdefault(fixture.room_id, {})
            counts[name] = counts.get(name, 0) + 1
    stairs_in = {s.room_id for s in fp.stairs if s.room_id}

    rooms = []
    for room in fp.rooms:
        entry = {"id": room.id, "area_m2": round(room.area_m2, 1)}
        if len(room.polygon) >= 3:
            box = _shape(room).minimum_rotated_rectangle
            xs, ys = box.exterior.coords.xy
            sides = sorted({round(math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1])), 1)
                            for i in range(2)})
            if len(sides) == 1:
                sides = sides * 2
            entry["size_m"] = f"{sides[0]} x {sides[-1]}"
        if room.label:
            entry["label"] = room.label
            entry["label_from"] = room.label_source or "unknown"
        entry["doors"] = doors.get(room.id, 0)
        entry["windows"] = windows.get(room.id, 0)
        if neighbours.get(room.id):
            entry["opens_to"] = sorted(neighbours[room.id])
        if fixtures.get(room.id):
            entry["fixtures"] = fixtures[room.id]
        if room.id in stairs_in:
            entry["has_stair"] = True
        if room.id in fp.exits:
            entry["exit"] = True
        rooms.append(entry)

    from app.llm.review import _stair_share

    by_id = {room.id: room for room in fp.rooms}
    stairs = [
        {"stair": i, "in_room": s.room_id, "treads": s.treads,
         "stair_share_of_room": round(_stair_share(s, by_id.get(s.room_id)), 2),
         "tread_depth_m": round(s.tread_depth_m, 2), "width_m": round(s.width_m, 2),
         "confirmed_by_person": s.verified}
        for i, s in enumerate(fp.stairs)
    ]
    openings = [
        {"opening": i, "kind": o.kind, "width_m": round(o.width_m, 2), "rooms": touches[i],
         "confidence": round(o.confidence, 2)}
        for i, o in enumerate(fp.openings)
    ]
    plan = {
        "source": fp.source_format,
        "scale_known": not any(w.startswith("Scale uncalibrated") for w in fp.warnings),
        "rooms": rooms,
        "stairs": stairs,
        "openings": openings,
    }
    if fp.corrections:
        plan["person_said_before"] = [c.text for c in fp.corrections[-8:]]
    return plan
