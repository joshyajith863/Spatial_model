"""Suggest small improvements to a plan: the walls stay where they are.

Each suggestion is a short list of edit ops (app/edits.py) that a person can
accept with one click and undo with another:

* add a window to a living space that has none, on a wall that faces outside;
* add a second window on another side, for cross ventilation;
* add a door to a room that has none, or a bedroom that is only reachable
  through another bedroom, a bathroom or the kitchen;
* move a WC/bathroom door from the kitchen or living room to the hall;
* swap the uses of two rooms (names only). Every pair of similar-sized rooms
  is tried and the plan scored before and after (daylight, room sizes, walk to
  a bathroom, kitchen beside the living room, ...); a swap is offered only
  when it solves more than it costs, with any trade-off spelled out.

These are rules of thumb on plain geometry and the room graph, not a check
against any building code, and they know nothing of structure or pipes. Each
suggestion is tried on a copy of the plan before it is offered.
"""

from __future__ import annotations

import math
from collections import deque
from itertools import combinations
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point as SPoint, Polygon
from shapely.ops import linemerge, unary_union

from app.edits import TYPICAL_AREA_M2, EditError, apply_ops, label_type
from app.models import NormalizedFloorplan

GROUP = {
    "Bedroom": "sleep", "Living Room": "living", "Dining Room": "living", "Playroom": "living",
    "Gym": "living", "Kitchen": "kitchen", "Kitchenette": "kitchen", "Office": "work",
    "Library": "work", "Workshop": "work",
    "Bathroom": "wet", "WC": "wet", "Sauna": "wet", "Laundry": "wet", "Utility Room": "wet",
    "Hallway": "circ", "Entrance": "circ", "Stair Hall": "circ",
    "Storage": "store", "Closet": "store", "Pantry": "store", "Dressing Room": "store",
    "Technical Room": "store",
    "Garage": "out", "Carport": "out", "Balcony": "out", "Terrace": "out", "Porch": "out",
}
HABITABLE = {"sleep", "living", "kitchen", "work"}

NEAR_M = 0.5            # a wall between two rooms is at most this thick (plus slack)
DOOR_M = 0.9
DOOR_MIN_WALL_M = 1.2   # shared wall a new door needs
WINDOW_M = 1.2
WINDOW_MIN_WALL_M = 1.5
MIN_BEDROOM_M2 = 7.0    # common minimum for a bedroom
MAX_SUGGESTIONS = 12
PROBE_M = (0.2, 0.35, 0.5, 0.7, 0.9, 1.1, 1.3)  # door swings are cut out of raster rooms
FIXED = {"Technical Room", "Sauna"}  # tied to a boiler, a stove, a flue
SWAP_RATIO = 1.6        # rooms this close in size can trade places
SWAP_GAIN = 1.5         # how much better the plan must score
PLUMBING = {"Bathroom", "WC", "Laundry", "Utility Room", "Kitchen", "Kitchenette"}


@dataclass
class Suggestion:
    id: str
    kind: str          # add_window | cross_ventilation | add_door | private_door | move_door | swap_rooms
    title: str
    why: str
    change: str        # what moves, in plain words
    impact: str        # "small" (one opening) or "medium" (a door moved, two uses swapped)
    priority: int      # 1 = most worth doing
    rooms: list[str]
    ops: list[dict]
    after: list[str] = field(default_factory=list)  # what the edit reports when applied

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("id", "kind", "title", "why", "change", "impact", "priority", "rooms", "ops", "after")}


# --- plan facts ------------------------------------------------------------------

class Facts:
    def __init__(self, fp: NormalizedFloorplan):
        self.fp = fp
        self.polys: dict[str, Polygon] = {}
        for room in fp.rooms:
            if len(room.polygon) >= 3:
                poly = Polygon([(p.x, p.y) for p in room.polygon])
                self.polys[room.id] = poly if poly.is_valid else poly.buffer(0)
        self._boxes = [(rid, p, p.bounds) for rid, p in self.polys.items() if not p.is_empty]
        self.rooms = {r.id: r for r in fp.rooms if r.id in self.polys}
        self.type = {rid: label_type(r.label) for rid, r in self.rooms.items()}
        self.group = {rid: GROUP.get(t or "") for rid, t in self.type.items()}
        self.doors: dict[str, set[str]] = {rid: set() for rid in self.rooms}
        self.door_index: dict[frozenset, list[int]] = {}
        self.windows: dict[str, list[int]] = {rid: [] for rid in self.rooms}
        for i, (opening, touching) in enumerate(((o, self.sides(o)) for o in fp.openings)):
            if opening.kind == "window":
                for rid in touching[:1]:
                    self.windows[rid].append(i)
            elif len(touching) == 2:
                a, b = touching
                self.doors[a].add(b)
                self.doors[b].add(a)
                self.door_index.setdefault(frozenset((a, b)), []).append(i)
            elif len(touching) == 1:
                self.doors[touching[0]].add("outside")

        union = unary_union([p.buffer(0.6, join_style=2) for p in self.polys.values()])
        self.footprint = union.buffer(-0.6, join_style=2)

    def sides(self, o) -> list[str]:
        """The room on each side of an opening, looking straight through it."""
        mx, my = (o.start.x + o.end.x) / 2, (o.start.y + o.end.y) / 2
        dx, dy = o.end.x - o.start.x, o.end.y - o.start.y
        n = math.hypot(dx, dy) or 1.0
        found = []
        far = PROBE_M[-1] + 0.01
        near = [(r, p) for r, p, (x0, y0, x1, y1) in self._boxes if x0 - far <= mx <= x1 + far and y0 - far <= my <= y1 + far]
        for sign in (1, -1):
            for d in PROBE_M:
                pt = SPoint(mx - sign * dy / n * d, my + sign * dx / n * d)
                hit = next((r for r, p in near if p.contains(pt)), None)
                if hit:
                    if hit not in found:
                        found.append(hit)
                    break
        return found

    def outside(self, rid: str) -> list[LineString]:
        """Straight stretches of the room's outline on the outside of the house."""
        part = self.polys[rid].exterior.intersection(self.footprint.boundary.buffer(0.35))
        rest = [p.buffer(NEAR_M) for r, p in self.polys.items() if r != rid]
        if rest:
            part = part.difference(unary_union(rest))
        return _segments(part)

    def name(self, rid: str) -> str:
        room = self.rooms[rid]
        return f"{room.label} ({rid})" if room.label else rid

    def area(self, rid: str) -> float:
        return float(self.rooms[rid].area_m2 or self.polys[rid].area)

    def shared(self, rid: str, other: str) -> LineString | None:
        """The longest straight stretch of `rid`'s outline along `other`."""
        segs = _segments(self.polys[rid].exterior.intersection(self.polys[other].buffer(NEAR_M)))
        return max(segs, key=lambda g: g.length, default=None)

    def free_on(self, line: LineString, width: float) -> LineString | None:
        """A `width` piece of `line`, as central as possible, clear of openings."""
        length = line.length
        if length < width + 0.3:
            return None
        taken = []
        for o in self.fp.openings:
            ol = LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])
            if ol.distance(line) > NEAR_M:
                continue
            t0, t1 = sorted((line.project(SPoint(o.start.x, o.start.y)), line.project(SPoint(o.end.x, o.end.y))))
            taken.append((t0 - 0.25, t1 + 0.25))
        lo, hi = 0.15 + width / 2, length - 0.15 - width / 2
        if lo > hi:
            return None
        centre = length / 2
        for step in range(0, 40):
            for sign in (1, -1):
                t = centre + sign * step * 0.1
                if not lo <= t <= hi:
                    continue
                if all(t + width / 2 <= a or t - width / 2 >= b for a, b in taken):
                    p0, p1 = line.interpolate(t - width / 2), line.interpolate(t + width / 2)
                    return LineString([p0, p1])
        return None

    def on_wall(self, piece: LineString) -> tuple[LineString, int | None]:
        """Move a piece of room outline onto the centre line of the wall beside it."""
        (x0, y0), (x1, y1) = piece.coords[0], piece.coords[-1]
        dx, dy = x1 - x0, y1 - y0
        n = math.hypot(dx, dy) or 1.0
        mid = SPoint((x0 + x1) / 2, (y0 + y1) / 2)
        best, best_d = None, NEAR_M
        for i, w in enumerate(self.fp.walls):
            wl = LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)])
            if wl.length < 1e-6:
                continue
            wx, wy = (w.end.x - w.start.x) / wl.length, (w.end.y - w.start.y) / wl.length
            if abs(wx * dx / n + wy * dy / n) < 0.95:
                continue
            d = wl.distance(mid)
            if d < best_d:
                best, best_d = (i, wl), d
        if best is None:
            return piece, None
        i, wl = best
        t0, t1 = wl.project(SPoint(x0, y0)), wl.project(SPoint(x1, y1))
        return LineString([wl.interpolate(t0), wl.interpolate(t1)]), i


def _segments(geom) -> list[LineString]:
    """The straight pieces of a clipped outline (wobbles under 8 cm ignored)."""
    lines = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "LineString" and not g.is_empty]
    if not lines:
        return []
    merged = linemerge(lines) if len(lines) > 1 else lines[0]
    out = []
    for line in getattr(merged, "geoms", [merged]):
        coords = list(line.simplify(0.08).coords)
        out += [LineString([a, b]) for a, b in zip(coords, coords[1:])]
    return out


def _opening_op(kind: str, line: LineString, wall: int | None) -> dict:
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    op = {"op": "add_opening", "kind": kind, "start": {"x": round(x0, 3), "y": round(y0, 3)},
          "end": {"x": round(x1, 3), "y": round(y1, 3)}}
    if wall is not None:
        op["wall_index"] = wall
    return op


def _line(o) -> LineString:
    return LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])


def _apart(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _facing(line: LineString) -> float:
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    return math.atan2(y1 - y0, x1 - x0) % math.pi


# --- rules -------------------------------------------------------------------------

def _place(f: Facts, kind: str, line: LineString, width: float) -> dict | None:
    piece = f.free_on(line, width)
    if piece is None:
        return None
    piece, wall = f.on_wall(piece)
    if wall is None or piece.length < 0.7 * width:
        return None  # no wall there to cut
    return _opening_op(kind, piece, wall)


def _window_on(f: Facts, segs: list[LineString]) -> dict | None:
    for seg in sorted(segs, key=lambda g: -g.length):
        if seg.length >= WINDOW_MIN_WALL_M:
            op = _place(f, "window", seg, min(WINDOW_M, seg.length - 0.4))
            if op:
                return op
    return None


def _door_between(f: Facts, a: str, b: str) -> dict | None:
    line = f.shared(a, b)
    if line is None or line.length < DOOR_MIN_WALL_M:
        return None
    return _place(f, "door", line, DOOR_M)


def _neighbours(f: Facts, rid: str) -> list[str]:
    """Rooms that share a wall with `rid` long enough for a door."""
    out = []
    for other in f.polys:
        if other != rid and f.polys[rid].distance(f.polys[other]) <= NEAR_M:
            line = f.shared(rid, other)
            if line is not None and line.length >= DOOR_MIN_WALL_M:
                out.append(other)
    return out


# --- swapping two rooms ------------------------------------------------------------

def _hops(f: Facts, start: str, goals: set[str]) -> int | None:
    seen, queue = {start}, deque([(start, 0)])
    while queue:
        rid, n = queue.popleft()
        if n and rid in goals:
            return n
        for other in f.doors.get(rid, ()):
            if other != "outside" and other not in seen:
                seen.add(other)
                queue.append((other, n + 1))
    return None


def _issues(f: Facts, use: dict[str, str | None], beside: dict[str, set[str]]) -> dict[tuple, tuple[float, str]]:
    """What is awkward about the plan if each room had the use in `use`:
    key -> (weight, sentence)."""
    group = {r: GROUP.get(t or "") for r, t in use.items()}
    wash = {r for r, t in use.items() if t in {"Bathroom", "WC"}}
    baths = {r for r, t in use.items() if t == "Bathroom"}
    living = {r for r, g in group.items() if g == "living"}
    out = {}
    for rid, kind in use.items():
        if kind is None:
            continue
        what, area = f"the {kind.lower() if kind != 'WC' else kind}", f.area(rid)
        near = beside[rid] | {d for d in f.doors[rid] if d != "outside"}
        if group[rid] in HABITABLE and not f.windows[rid]:
            out[("window", kind, rid)] = (3.0, f"{what} has no window")
        lo, hi = TYPICAL_AREA_M2.get(kind, (0.0, 1e9))
        lo = MIN_BEDROOM_M2 if kind == "Bedroom" else lo
        if area < lo:
            out[("small", kind, rid)] = (2.0, f"{what} is small at {area:.1f} m²")
        elif area > hi:
            out[("large", kind, rid)] = (2.0, f"{what} is oversized at {area:.0f} m²")
        if kind == "Bedroom":
            hops = _hops(f, rid, wash)
            if hops and hops > 2:
                out[("far", kind, rid)] = (float(min(hops - 2, 3)),
                                           f"{what} is {hops} doors from a bathroom or WC")
            hops = _hops(f, rid, baths) if wash - baths else None
            if hops and hops > 2:
                out[("bath", kind, rid)] = (0.5 * min(hops - 2, 3), f"{what} is {hops} doors from the bathroom")
            if any(group[o] == "kitchen" for o in f.doors[rid] if o != "outside"):
                out[("kitchen", kind, rid)] = (1.0, f"{what} opens onto the kitchen")
            if any(use[o] in {"Garage", "Technical Room", "Workshop"} for o in beside[rid]):
                out[("noise", kind, rid)] = (1.0, f"{what} shares a wall with a noisy room")
        if kind == "Sauna" and baths and not near & baths:
            out[("sauna", kind, rid)] = (3.0, f"{what} is cut off from the bathroom")
        if group[rid] == "kitchen" and living and not near & living:
            out[("apart", kind, rid)] = (2.0, f"{what} is not beside a living or dining room")
        if kind in {"Bathroom", "WC"}:
            doors = {group[o] for o in f.doors[rid] if o != "outside"}
            if doors & {"kitchen", "living"} and "circ" not in doors:
                out[("open", kind, rid)] = (1.5, f"{what} opens straight onto where people eat or sit")
    return out


def _swaps(f: Facts) -> list[Suggestion]:
    use = dict(f.type)
    beside = {r: set(_neighbours(f, r)) for r in f.rooms}
    before = _issues(f, use, beside)
    movable = [r for r in f.rooms if use[r] and use[r] not in FIXED and f.group[r] not in {None, "circ", "out"}]
    found = []
    for a, b in combinations(movable, 2):
        ratio = f.area(a) / max(f.area(b), 0.1)
        if use[a] == use[b] or not 1 / SWAP_RATIO <= ratio <= SWAP_RATIO:
            continue
        after = _issues(f, {**use, a: use[b], b: use[a]}, beside)
        pipes = [use[r] for r in (a, b) if use[r] in PLUMBING]
        gain = sum(w for w, _ in before.values()) - sum(w for w, _ in after.values()) - 1.5 * len(pipes)
        if gain >= SWAP_GAIN:
            solved = [t for k, (_, t) in before.items() if k not in after]
            costs = [t for k, (_, t) in after.items() if k not in before]
            found.append((gain, a, b, solved, costs, pipes))
    out, taken = [], set()
    for _gain, a, b, solved, costs, pipes in sorted(found, key=lambda x: -x[0]):
        if a in taken or b in taken:
            continue
        taken |= {a, b}
        why = "Now " + "; ".join(solved) + ". Swapping the two fixes that."
        if costs:
            why += " Trade-off: afterwards " + "; ".join(costs) + "."
        if pipes:
            why += f" Water and drains for the {' and '.join(p.lower() for p in pipes)} have to move too."
        out.append(Suggestion(
            f"swap:{a}:{b}", "swap_rooms", f"Swap the {use[a].lower()} and the {use[b].lower()}", why,
            f"{f.name(a)} and {f.name(b)} trade places ({f.area(a):.0f} and {f.area(b):.0f} m²); no walls move.",
            "medium", 2, [a, b], [{"op": "swap_rooms", "rooms": [a, b]}]))
    return out


def suggest(fp: NormalizedFloorplan) -> list[Suggestion]:
    f = Facts(fp)
    if not f.rooms:
        return []
    out: list[Suggestion] = []

    for rid in f.rooms:
        kind, group, doors = f.type[rid], f.group[rid], f.doors[rid]
        what = kind.lower() if kind and kind != "WC" else kind

        # A living space without a window, or with windows on one side only.
        if group in HABITABLE:
            segs = f.outside(rid)
            if not f.windows[rid]:
                op = _window_on(f, segs)
                if op:
                    out.append(Suggestion(
                        f"window:{rid}", "add_window", f"Give the {what} a window",
                        f"{f.name(rid)} has no window, but one of its walls faces outside.",
                        "Add a window in that wall.", "small", 1, [rid], [op]))
            elif f.area(rid) >= 9.0:
                has = [_facing(_line(fp.openings[i])) for i in f.windows[rid]]
                other = [g for g in segs if all(_apart(_facing(g), h) > math.radians(30) for h in has)]
                op = _window_on(f, other) if all(_apart(h, has[0]) < math.radians(30) for h in has) else None
                if op:
                    out.append(Suggestion(
                        f"vent:{rid}", "cross_ventilation", f"A second window for the {what}",
                        f"The windows of {f.name(rid)} are all in parallel walls. One in the side wall lets "
                        "air cross the room and brings light from a second direction.",
                        "Add a window in the side wall.", "small", 3, [rid], [op]))

        # A room nobody can walk into. The door may just have been missed.
        if not doors and group != "out":
            rank = {"circ": 0, "living": 1, None: 2, "kitchen": 3, "work": 4}
            if group in {"store", "wet"}:
                rank["sleep"] = 5
            options = [o for o in _neighbours(f, rid) if f.group[o] in rank]
            for other in sorted(options, key=lambda o: (rank[f.group[o]], -f.area(o))):
                op = _door_between(f, rid, other)
                if op:
                    out.append(Suggestion(
                        f"door:{rid}:{other}", "add_door", f"Add a door to {f.name(rid)}",
                        f"No door into {f.name(rid)} was read from the plan. If the drawing has one, "
                        "it was missed; if not, the room cannot be reached.",
                        f"Add a door from {f.name(other)}.", "small", 1, [rid, other], [op]))
                    break

        # A bedroom reached only through another private room.
        via = {f.group.get(o) for o in doors if o != "outside"}
        if kind == "Bedroom" and doors and "outside" not in doors and via <= {"sleep", "wet", "kitchen", "store"}:
            for other in _neighbours(f, rid):
                op = _door_between(f, rid, other) if f.group[other] in {"circ", "living"} else None
                if op:
                    through = " and ".join(f.name(o) for o in sorted(doors))
                    out.append(Suggestion(
                        f"private:{rid}:{other}", "private_door", "Give the bedroom its own door",
                        f"{f.name(rid)} is only reached through {through}.",
                        f"Add a door from {f.name(other)}.", "small", 1, [rid, other], [op]))
                    break

        # A WC or bathroom opening where people eat or sit, with a hall beside it.
        bad = sorted(o for o in doors if f.group.get(o) in {"kitchen", "living"})
        if kind in {"WC", "Bathroom"} and bad and "circ" not in via:
            for other in _neighbours(f, rid):
                op = _door_between(f, rid, other) if f.group[other] == "circ" else None
                if op:
                    old = f.door_index[frozenset((rid, bad[0]))]
                    out.append(Suggestion(
                        f"move:{rid}:{other}", "move_door", f"Open the {what} onto the hall",
                        f"{f.name(rid)} opens straight into {f.name(bad[0])}; a hall between them is "
                        "more private.",
                        f"Wall up that door and add one from {f.name(other)}.", "medium", 2,
                        [rid, other], [*({"op": "delete_opening", "opening": i} for i in old), op]))
                    break

    out += _swaps(f)

    # Keep only what applies cleanly, one per id, best first.
    seen, ok = set(), []
    for s in sorted(out, key=lambda s: (s.priority, s.impact != "small")):
        if s.id in seen:
            continue
        seen.add(s.id)
        trial = fp.model_copy(deep=True)
        try:
            result = apply_ops(trial, s.ops, source="human")
        except EditError:
            continue
        s.after = result.messages
        ok.append(s)
    return ok[:MAX_SUGGESTIONS]


def report(fp: NormalizedFloorplan) -> dict:
    found = suggest(fp)
    unnamed = [r.id for r in fp.rooms if not r.label]
    notes = []
    if unnamed:
        notes.append(f"{len(unnamed)} room(s) have no name ({', '.join(unnamed[:6])}"
                     f"{'…' if len(unnamed) > 6 else ''}); name them for sharper suggestions.")
    if not found and len(unnamed) < len(fp.rooms):
        notes.append("Nothing to suggest for the named rooms: their windows, doors and neighbours look fine.")
    return {"suggestions": [s.as_dict() for s in found], "notes": notes}
