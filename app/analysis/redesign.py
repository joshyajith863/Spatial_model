"""Make new versions of a plan from what someone wishes for.

Each wish (app/analysis/wishes.py) is tried in many ways: the wall to every
neighbour is moved, a strip or a corner is cut from every room, a room that
could do the job changes its use. After each try the plan is repaired (a room
that lost its door or window gets one) and then judged:

* hard rules throw a version out: a room too small or too narrow for its use,
  a room nobody can reach without crossing a bedroom or bathroom, a living
  space that lost its window, a stair in the way, a room that was to be kept;
* the rest are scored: how much of each wish came true, what gets awkward
  (the same rules of thumb as improve.py), what other rooms lose, how much
  wall is built and taken down, how far new pipes run.

The best few that differ in idea are offered. Nothing is applied here. These
are sketches: the plan does not say which walls carry the house.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point as SPoint, Polygon
from shapely.ops import unary_union

from app.analysis import improve
from app.analysis.improve import GROUP, HABITABLE, Facts
from app.analysis.reshape import ReshapeError, carve, close, copy, join, name, push, shape, shared_walls, wall_thickness
from app.analysis.wishes import Wish, WishError
from app.edits import apply_ops, label_type
from app.models import NormalizedFloorplan, Opening, Point

PATIENCE_S = 25      # after this long, the best found so far is taken
LIMIT = 3            # versions offered
BEAM = 5             # plans carried from one wish to the next
MORE = 0.25          # "bigger" means a quarter bigger
MUCH_MORE = 0.5

# The least a room needs: m², and metres across.
LEAST = {"Bedroom": (7.0, 2.4), "Living Room": (10.0, 2.7), "Dining Room": (6.0, 2.3), "Kitchen": (5.0, 1.8),
         "Kitchenette": (2.0, 1.4), "Bathroom": (2.8, 1.4), "WC": (1.2, 0.85), "Office": (5.0, 2.0), "Library": (5.0, 2.0),
         "Hallway": (1.0, 0.9), "Entrance": (1.0, 0.9), "Stair Hall": (1.0, 0.9), "Laundry": (2.0, 1.3),
         "Utility Room": (2.0, 1.3), "Sauna": (2.0, 1.4), "Closet": (0.5, 0.6), "Playroom": (6.0, 2.3), "Gym": (6.0, 2.3)}
USUAL = {"Bathroom": 4.4, "WC": 1.8, "Bedroom": 10.5, "Office": 8.0, "Storage": 3.0, "Closet": 2.0, "Kitchen": 9.0, "Kitchenette": 4.0,
         "Dining Room": 10.0, "Living Room": 16.0, "Laundry": 4.0, "Utility Room": 5.0, "Pantry": 2.0, "Hallway": 4.0,
         "Entrance": 3.0, "Dressing Room": 4.0, "Gym": 12.0, "Playroom": 12.0, "Library": 9.0, "Sauna": 4.0,
         "Workshop": 10.0, "Technical Room": 4.0}
SPARE = {"Office", "Storage", "Library", "Gym", "Playroom", "Workshop", "Dining Room", "Closet", "Dressing Room", "Utility Room"}
PRIVATE = {"sleep", "wet", "store", "work"}       # not rooms to walk through
BESIDE_BED = {"Bathroom", "WC", "Closet", "Dressing Room", "Storage"}   # may open off a bedroom only
DOOR_RANK = {"circ": 0, "living": 1, None: 2, "kitchen": 3, "work": 5, "sleep": 5, "store": 6, "wet": 7, "out": 8}


@dataclass
class Version:
    title: str
    changes: list[str]
    notes: list[str]
    rooms: list[str]
    floorplan: NormalizedFloorplan
    score: float
    walls: dict[str, list]       # "built" and "down": [x0, y0, x1, y1] lines, to draw

    def as_dict(self) -> dict:
        return {"title": self.title, "changes": self.changes, "notes": self.notes, "rooms": self.rooms, "walls": self.walls,
                "floorplan": self.floorplan.model_dump()}


@dataclass
class _Try:
    fp: NormalizedFloorplan
    moves: list[tuple[str, tuple]] = field(default_factory=list)     # (words, what was done to which rooms)
    made: dict[int, str] = field(default_factory=dict)               # wish number -> the room it made
    cost: float = 0.0
    facts: Facts | None = None


# --- judging one plan -----------------------------------------------------------------

def _roomy(poly: Polygon, width: float) -> float:
    """The share of a room that is at least `width` across; 0 if narrower parts split it."""
    core = poly.buffer(-(width / 2 - 0.02))
    if core.is_empty or (core.geom_type != "Polygon" and max(g.area for g in core.geoms) < 0.95 * core.area):
        return 0.0
    return core.buffer(width / 2 - 0.02, join_style=2).intersection(poly).area / poly.area


def _open_length(fp: NormalizedFloorplan, poly: Polygon, near: list | None = None) -> float:
    """Metres of a room's outline with no wall or opening behind it. The square
    a door swings over is cut out of scanned rooms: `near` those doors is fine."""
    outline = poly.exterior
    for o in [*fp.walls, *fp.openings]:
        line = LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])
        half = (getattr(o, "thickness_m", None) or 0.2) / 2 + 0.2
        if line.distance(outline) < half:
            outline = outline.difference(line.buffer(half))
    for at in near or []:
        outline = outline.difference(at)
    return outline.length


def _square(poly: Polygon) -> float:
    return poly.area / max(poly.minimum_rotated_rectangle.area, 0.01)


def _outside(f: Facts) -> set[str]:
    return {r for r, d in f.doors.items() if "outside" in d}


def _reached(f: Facts) -> set[str]:
    """Rooms one can get to without crossing a private room."""
    start = {r for r in _outside(f) if f.group[r] not in PRIVATE} | {r for r in f.fp.exits if r in f.rooms} \
        or {r for r in f.rooms if f.group[r] == "circ"} or {max(f.rooms, key=f.area)}
    seen, todo = set(start), list(start)
    while todo:
        rid = todo.pop()
        for other in f.doors[rid]:
            if other == "outside" or other in seen:
                continue
            if f.group[rid] in PRIVATE and not (f.group[rid] == "sleep" and f.type[other] in BESIDE_BED):
                continue
            seen.add(other)
            todo.append(other)
    return seen


def _lost(f: Facts, was: _Before) -> list[str]:
    """Rooms that could be reached and no longer can. Where the way in was
    never read, a new room only has to open to its neighbour."""
    reached = _reached(f)
    return sorted(r for r in f.rooms if r not in reached
                  and (r in was.reached or (r not in was.area and not any(o in was.area and o not in was.reached for o in f.doors[r]))))


class _Before:
    """What the plan was like, to judge the versions against."""

    def __init__(self, fp: NormalizedFloorplan):
        self.fp, self.f = fp, Facts(fp)
        self.reached, self.outside = _reached(self.f), _outside(self.f)
        self.issues = _awkward(self.f)
        self.area = {r: self.f.area(r) for r in self.f.rooms}
        self.roomy = {r: _roomy(p, LEAST.get(self.f.type[r] or "", (1.0, 0.8))[1]) for r, p in self.f.polys.items()}
        self.open = {r: _open_length(fp, p) for r, p in self.f.polys.items()}
        self.swings = [LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)]).buffer(1.05) for o in fp.openings if o.kind == "door"] \
            if fp.source_format == "raster" else []


def _awkward(f: Facts) -> dict:
    return improve._issues(f, dict(f.type), {r: set(improve._neighbours(f, r)) for r in f.rooms})


def _broken(f: Facts, was: _Before) -> str | None:
    """Why this plan is no good, or None. What was wrong before may stay as it was."""
    for rid, poly in f.polys.items():
        kind = f.type[rid]
        same = rid in was.area and was.f.type[rid] == kind and abs(poly.symmetric_difference(was.f.polys[rid]).area) < 0.02
        least, width = LEAST.get(kind or "", (1.0, 0.8))
        if not same:
            if f.area(rid) < least and f.area(rid) < was.area.get(rid, least) - 0.02:
                return f"{name(f.fp, rid)} would be too small"
            if _roomy(poly, width) < min(0.9, was.roomy.get(rid, 1.0) - 0.04):
                return f"{name(f.fp, rid)} would be too narrow"
            if f.group[rid] in PRIVATE and _square(poly) < min(0.8 if f.group[rid] in {"wet", "store"} else 0.75, _square(was.f.polys[rid]) - 0.02 if rid in was.area else 1.0):
                return f"{name(f.fp, rid)} would get an awkward shape"
            if rid in was.area and was.f.doors[rid] and not f.doors[rid]:
                return f"{name(f.fp, rid)} would lose its door"
            bare = _open_length(f.fp, poly) - was.open.get(rid, 0.0)
            if bare > 0.3 and (rid in was.area or _open_length(f.fp, poly, was.swings) > 0.3):
                return f"{name(f.fp, rid)} would be open on one side"
        had = rid not in was.area or was.f.windows[rid] or was.f.group[rid] not in HABITABLE
        if f.group[rid] in HABITABLE and not f.windows[rid] and had:
            return f"{name(f.fp, rid)} would have no window"
    lost = _lost(f, was)
    if lost:
        return f"{name(f.fp, lost[0])} could only be reached through a private room"
    if len(_outside(f)) < len(was.outside) and was.outside & set(f.rooms) - _outside(f):
        return "a door to the outside would go"
    if any(f.group[r] in {"sleep", "wet"} for r in _outside(f) - was.outside):
        return "the front door would open into a private room"
    return None


# --- repairing ------------------------------------------------------------------------------

def _open(fp: NormalizedFloorplan, op: dict | None) -> bool:
    if op is None:
        return False
    start, end = Point(**op["start"]), Point(**op["end"])
    fp.openings.append(Opening(kind=op["kind"], start=start, end=end, width_m=round(math.dist((start.x, start.y), (end.x, end.y)), 3),
                               wall_index=op.get("wall_index"), verified=True))
    return True


def _door_to_best(fp: NormalizedFloorplan, rid: str, ok=None) -> bool:
    f = Facts(fp)
    reached = _reached(f)
    near = [o for o in improve._neighbours(f, rid) if o not in f.doors[rid] and (ok is None or o in ok)]
    rank = {**DOOR_RANK, **({"kitchen": 0} if f.type[rid] == "Pantry" else {})}
    if f.type[rid] in BESIDE_BED and any(t == f.type[rid] and r != rid for r, t in f.type.items()):
        rank["sleep"] = 2.5
    return any(_open(fp, improve._door_between(f, rid, o)) for o in sorted(near, key=lambda o: (o not in reached, rank[f.group[o]], -f.area(o))))


def _only_door(fp: NormalizedFloorplan, rid: str, other: str) -> None:
    """A private room keeps one door: the one to `other`."""
    f = Facts(fp)
    close(fp, [i for pair, idx in f.door_index.items() if rid in pair and other not in pair for i in idx])


def _repair(fp: NormalizedFloorplan, was: _Before) -> Facts:
    """Give rooms back the doors and windows the change took. The facts of the result."""
    f = Facts(fp)
    for pair in was.f.door_index:                 # doors between rooms that are both still there
        a, b = tuple(pair)
        if a in f.rooms and b in f.rooms and b not in f.doors[a] and {f.group[a], f.group[b]} & {"circ", "living"}:
            if _open(fp, improve._door_between(f, a, b)):
                f = Facts(fp)
    for _ in range(3):                            # rooms nobody can reach
        reached, lost = _reached(f), _lost(f, was)
        if not lost or not any(_door_to_best(fp, r, reached) for r in lost):
            break
        f = Facts(fp)
    for rid in f.rooms:
        want = f.group[rid] in HABITABLE and (rid not in was.area or was.f.windows[rid] or was.f.group[rid] not in HABITABLE)
        fewer = rid in was.area and len(f.windows[rid]) < len(was.f.windows[rid]) and f.area(rid) > 0.7 * was.area[rid]
        nice = rid not in was.area and f.group[rid] == "wet"
        if ((want or nice) and not f.windows[rid]) or fewer:
            if _open(fp, improve._window_on(f, f.outside(rid))):
                f = Facts(fp)
    return f


# --- ways to make a wish come true ---------------------------------------------------------------

def _of(fp: NormalizedFloorplan, rid: str) -> str:
    return name(fp, rid)


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _tell(text: str) -> str:
    return _cap(text.removeprefix("the "))


def _nudges(fp: NormalizedFloorplan, grow: str | None, shrink: str | None, amount: float, fixed: set[str], was: _Before, why: list[str]):
    """Sound moves of one wall that give `grow` (or take from `shrink`) `amount` m², or as much of it as goes."""
    rid = grow or shrink
    for other in [r.id for r in fp.rooms if r.id != rid and r.id not in fixed]:
        for s in shared_walls(fp, *((rid, other) if grow else (other, rid)))[:2]:
            for part in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.2):
                by = round(amount * part / s.length, 2)
                if by < 0.1:
                    break
                try:
                    new = push(fp, s, by)
                except ReshapeError as exc:
                    why.append(str(exc))
                    continue
                bad = _broken(_repair(new, was), was)
                if not bad:
                    yield other, part, new
                    break
                why.append(bad)


def _resize(t: _Try, w: Wish, was: _Before, fixed: set[str], why: list[str]):
    up = w.do == "bigger"
    rid = w.rooms[0]
    now = next(r.area_m2 for r in t.fp.rooms if r.id == rid)
    more = w.by_m2 or (abs(w.to_m2 - now) if w.to_m2 else max(1.2, now * (MUCH_MORE if w.much else MORE)))
    todo = [(t.fp, more, [])]
    for _ in range(3):
        following = []
        for fp, amount, from_ in todo:
            for other, part, new in _nudges(fp, rid if up else None, None if up else rid, amount, fixed | {o for o, _ in from_}, was, why):
                left = amount * (1 - part)
                taken = [*from_, (other, part)]
                others = [_of(t.fp, o) for o, _ in taken]
                words = (f"{_tell(_of(t.fp, rid))} takes from {_listed(others)}" if up
                         else f"{_cap(_listed(others))} take{'s' if len(others) == 1 else ''} from {_of(t.fp, rid)}")
                yield _Try(new, [*t.moves, (words, (w.do, rid, *sorted(o for o, _ in taken)))], dict(t.made), t.cost)
                if left > 0.8:
                    following.append((new, left, taken))
        todo = sorted(following, key=lambda x: x[1])[:3]
        if not todo:
            return


def _boxes(fp: NormalizedFloorplan, rid: str, area: float, width: float):
    """Strips along each side and corners of a room, about `area` m² inside the walls."""
    poly, t = shape(next(r for r in fp.rooms if r.id == rid)), wall_thickness(fp)
    ring = list(poly.simplify(0.05).exterior.coords)
    a, b = max(zip(ring, ring[1:]), key=lambda e: math.dist(*e))
    n = math.dist(a, b)
    d = ((b[0] - a[0]) / n, (b[1] - a[1]) / n)
    uv = [(x * d[0] + y * d[1], -x * d[1] + y * d[0]) for x, y in ring]
    (u0, u1), (v0, v1) = ((min(c), max(c)) for c in zip(*uv))
    e = 0.05                              # the sides on existing walls lie just outside the room

    def box(ua, va, ub, vb):
        return Polygon([(u * d[0] - v * d[1], u * d[1] + v * d[0]) for u, v in ((ua, va), (ub, va), (ub, vb), (ua, vb))])

    lu, lv = u1 - u0, v1 - v0
    for size in (area, 1.25 * area, 0.8 * area):
        wide, deep = size / lv + t / 2, size / lu + t / 2
        if width <= wide - t / 2 and wide < lu - 0.8:
            yield "strip", box(u0 - e, v0 - e, u0 + wide, v1 + e)
            yield "strip", box(u1 - wide, v0 - e, u1 + e, v1 + e)
        if width <= deep - t / 2 and deep < lv - 0.8:
            yield "strip", box(u0 - e, v0 - e, u1 + e, v0 + deep)
            yield "strip", box(u0 - e, v1 - deep, u1 + e, v1 + e)
        for across in sorted({round(x, 2) for x in (width, math.sqrt(size), size / width)}):
            du, dv = across + t / 2, size / across + t / 2
            if min(across, size / across) < width - 0.01 or du > lu - 0.8 or dv > lv - 0.8:
                continue
            for left in (True, False):
                for low in (True, False):
                    ua, ub = (u0 - e, u0 + du) if left else (u1 - du, u1 + e)
                    va, vb = (v0 - e, v0 + dv) if low else (v1 - dv, v1 + e)
                    yield "corner", box(ua, va, ub, vb)


def _label(fp: NormalizedFloorplan, kind: str) -> str:
    taken = {r.label for r in fp.rooms}
    return kind if kind not in taken else next(f"{kind} {i}" for i in range(2, 100) if f"{kind} {i}" not in taken)


def _add(t: _Try, w: Wish, was: _Before, fixed: set[str], number: int):
    kind, group = w.kind, GROUP.get(w.kind or "")
    if group == "out":
        raise WishError(f"A {kind.lower()} would go outside the present walls. I can only rearrange what is inside them so far.")
    least, width = LEAST.get(kind, (1.0, 0.8))
    area = w.to_m2 or USUAL.get(kind, 6.0)
    near = w.rooms[0] if w.rooms else None
    ensuite = near and next((GROUP.get(label_type(r.label) or "") for r in t.fp.rooms if r.id == near), None) == "sleep" and kind in BESIDE_BED

    for r in t.fp.rooms:                               # a room that is there gets the new use
        if r.id in fixed or r.id in t.made.values() or label_type(r.label) not in SPARE or label_type(r.label) == kind or r.id == near:
            continue
        if not least <= r.area_m2 <= max(2.5 * area, least * 2.5) or (w.to_m2 and abs(r.area_m2 - w.to_m2) > 0.25 * w.to_m2):
            continue
        if near and not shared_walls(t.fp, r.id, near):
            continue
        new = copy(t.fp)
        room = next(x for x in new.rooms if x.id == r.id)
        old = _of(t.fp, r.id)
        room.label, room.label_source, room.label_reason = _label(t.fp, kind), "human", "set by a redesign"
        if ensuite:
            _open(new, improve._door_between(Facts(new), r.id, near))
        _repair(new, was)
        yield _Try(new, [*t.moves, (f"{_cap(old)} becomes {room.label.lower() if kind != 'WC' else room.label}", ("become", r.id, kind))],
                   {**t.made, number: r.id}, t.cost + 2.0)

    for r in list(t.fp.rooms):                         # a part of a room is walled off
        rkind = label_type(r.label)
        if r.id in fixed or rkind in {"Bathroom", "WC", "Stair Hall", "Sauna"} or GROUP.get(rkind or "") == "out":
            continue
        if r.area_m2 < 0.8 * area + LEAST.get(rkind or "", (1.0, 0.8))[0]:
            continue
        for how, box in _boxes(t.fp, r.id, area, width):
            try:
                new, made = carve(t.fp, r.id, box, _label(t.fp, kind))
            except ReshapeError:
                continue
            polys = {x.id: shape(x) for x in new.rooms if x.id in (made, r.id)}
            if polys[made].area < least or _roomy(polys[made], width) < 0.9 or _square(polys[made]) < 0.75 \
                    or _roomy(polys[r.id], LEAST.get(rkind or "", (1.0, 0.8))[1]) < min(0.9, was.roomy.get(r.id, 1.0) - 0.04) \
                    or _open_length(new, polys[made], was.swings) > 0.3:
                continue
            f = Facts(new)
            if near and made != near:
                beside = improve._neighbours(f, made)
                if near not in beside:
                    continue
                if ensuite and near not in f.doors[made] and not _open(new, improve._door_between(f, made, near)):
                    continue
            elif not f.doors[made] - {"outside"} and not _door_to_best(new, made):
                continue
            f = Facts(new)
            if group in PRIVATE:
                ways = [o for o in f.doors[made] if o != "outside"]
                if not ways:
                    if not _door_to_best(new, made):
                        continue
                    f = Facts(new)
                    ways = [o for o in f.doors[made] if o != "outside"]
                if ways:
                    best = near if ensuite else min(ways, key=lambda o: (DOOR_RANK[f.group[o]], o))
                    if not ensuite and DOOR_RANK[f.group[best]] > 1 and _door_to_best(new, made, {x for x, g in f.group.items() if g in {"circ", "living"}}):
                        f = Facts(new)
                        best = min((o for o in f.doors[made] if o != "outside"), key=lambda o: (DOOR_RANK[f.group[o]], o))
                    _only_door(new, made, best)
            f = _repair(new, was)
            yield _Try(new, [*t.moves, (f"{_label(t.fp, kind)} {'in a corner' if how == 'corner' else 'at one end'} of {_of(t.fp, r.id)}", ("add", kind, r.id, how))],
                       {**t.made, number: made}, t.cost, f)


def _join(t: _Try, w: Wish, was: _Before):
    fp = t.fp
    order = {"Living Room": 0, "Dining Room": 1, "Kitchen": 2}
    rooms = sorted(({r.id: r for r in fp.rooms}[i] for i in w.rooms), key=lambda r: (order.get(label_type(r.label) or "", 9), -r.area_m2))
    names = list(dict.fromkeys(r.label for r in rooms if r.label))
    words = f"{_cap(_listed([_of(t.fp, r.id) for r in rooms]))} become one room"
    try:
        keep, rest = rooms[0].id, [r.id for r in rooms[1:]]
        while rest:                                    # whichever touches what is joined so far
            other = next((o for o in rest if shared_walls(fp, keep, o)), rest[0])
            fp = join(fp, keep, other, " and ".join(names) or None)
            rest.remove(other)
    except ReshapeError as exc:
        raise WishError(str(exc)) from exc
    _repair(fp, was)
    yield _Try(fp, [*t.moves, (words, ("join", *w.rooms))], dict(t.made), t.cost)


def _remove(t: _Try, w: Wish, was: _Before, fixed: set[str]):
    rid = w.rooms[0]
    for r in t.fp.rooms:
        if r.id == rid or r.id in fixed:
            continue
        try:
            new = join(t.fp, r.id, rid)
        except ReshapeError:
            continue
        _repair(new, was)
        yield _Try(new, [*t.moves, (f"{_cap(_of(t.fp, r.id))} takes over {_of(t.fp, rid)}", ("remove", rid, r.id))], dict(t.made), t.cost)


def _rename(t: _Try, w: Wish, was: _Before, number: int):
    a = w.rooms[0]
    if w.do == "swap":
        b = w.rooms[1]
        op, words, key = {"op": "swap_rooms", "rooms": [a, b]}, f"{_cap(_of(t.fp, a))} and {_of(t.fp, b)} trade places", ("swap", a, b)
    else:
        op = {"op": "set_label", "room": a, "label": _label(t.fp, w.kind)}
        words, key = f"{_cap(_of(t.fp, a))} becomes {op['label'] if w.kind == 'WC' else op['label'].lower()}", ("become", a, w.kind)
    new = copy(t.fp)
    apply_ops(new, [op])
    _repair(new, was)
    yield _Try(new, [*t.moves, (words, key)], {**t.made, number: a}, t.cost)


def _ways(t: _Try, w: Wish, was: _Before, fixed: set[str], number: int, why: list[str]):
    here = {r.id for r in t.fp.rooms}
    if any(r not in here for r in w.rooms):
        return []
    if w.do in ("bigger", "smaller"):
        return _resize(t, w, was, fixed, why)
    return {"add": lambda: _add(t, w, was, fixed, number), "join": lambda: _join(t, w, was),
            "remove": lambda: _remove(t, w, was, fixed), "swap": lambda: _rename(t, w, was, number),
            "become": lambda: _rename(t, w, was, number)}[w.do]()


# --- scoring ------------------------------------------------------------------------------------------

def _missed(t: _Try, w: Wish, number: int, was: _Before) -> float:
    """0 when the wish came true, up to 1 when nothing of it did."""
    area = {r.id: r.area_m2 for r in t.fp.rooms}
    if w.do in ("bigger", "smaller"):
        rid = w.rooms[0]
        if rid not in area or rid not in was.area:
            return 0.0 if rid not in was.area else 1.0
        old = was.area[rid]
        want = w.by_m2 or (abs(w.to_m2 - old) if w.to_m2 else max(1.2, old * (MUCH_MORE if w.much else MORE)))
        got = (area[rid] - old) * (1 if w.do == "bigger" else -1)
        return min(max(1 - got / want, 0.0), 1.0) if want > 0.05 else 0.0
    if w.do == "add" and w.to_m2:
        return min(abs(area.get(t.made.get(number, ""), 0.0) - w.to_m2) / w.to_m2, 1.0)
    return 0.0


def _wall_lines(fp: NormalizedFloorplan):
    return unary_union([LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in fp.walls])


def _wall_change(old: NormalizedFloorplan, new: NormalizedFloorplan):
    """(walls built, walls taken down), as lines"""
    a, b = _wall_lines(old), _wall_lines(new)
    return b.difference(a.buffer(0.04)), a.difference(b.buffer(0.04))


def _strokes(geom) -> list[list[float]]:
    lines = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "LineString" and g.length > 0.1]
    return [[round(c, 3) for c in (*g.coords[0], *g.coords[-1])] for g in lines]


def _score(t: _Try, f: Facts, was: _Before, wishes: list[Wish]) -> tuple[float, dict]:
    issues = _awkward(f)
    score = t.cost + sum(w for w, _ in issues.values()) - sum(w for w, _ in was.issues.values())
    score += sum(6 * _missed(t, w, i, was) for i, w in enumerate(wishes) if i in t.made or w.do in ("bigger", "smaller"))
    built, down = _wall_change(was.fp, t.fp)
    score += 0.12 * (built.length + down.length)
    asked = {r for w in wishes if w.do in ("smaller", "remove", "join") for r in w.rooms}
    for rid, old in was.area.items():
        if rid in f.rooms and rid not in asked:
            score += 8 * max(1 - f.area(rid) / old, 0.0) ** 2
        if rid in f.rooms and len(f.windows[rid]) < len(was.f.windows[rid]):
            score += 0.4
    plumbed = [p for r, p in was.f.polys.items() if was.f.group[r] in {"wet", "kitchen"}]
    for rid, poly in f.polys.items():
        if rid in was.area and poly.symmetric_difference(was.f.polys[rid]).area < 0.02 and was.f.type[rid] == f.type[rid]:
            continue
        around = poly.minimum_rotated_rectangle
        score += 4 * (1 - poly.area / around.area)
        xs = list(around.exterior.coords)
        sides = sorted((math.dist(xs[0], xs[1]), math.dist(xs[1], xs[2])))
        if f.group[rid] != "circ":
            score += max(sides[1] / max(sides[0], 0.1) - 2.0, 0.0)
        if f.group[rid] == "wet" and was.f.group.get(rid) != "wet" and plumbed:
            score += min(0.4 * max(min(p.distance(poly) for p in plumbed) - 0.5, 0.0), 2.0)
    return score, issues


# --- telling ---------------------------------------------------------------------------------------------

def _describe(t: _Try, f: Facts, was: _Before, wishes: list[Wish], issues: dict, score: float) -> Version:
    changes, rooms = [], []
    old = {r.id: r for r in was.fp.rooms}
    for r in t.fp.rooms:
        label = r.label or r.id.replace("_", " ")
        o = old.get(r.id)
        if o is None:
            changes.append(f"New: {label}, {r.area_m2:.1f} m²")
        elif o.label != r.label:
            changes.append(f"{o.label or o.id.replace('_', ' ')} is now {label}, {r.area_m2:.1f} m²")
        elif abs(o.area_m2 - r.area_m2) > 0.05:
            changes.append(f"{label}: {o.area_m2:.1f} → {r.area_m2:.1f} m²")
        else:
            continue
        rooms.append(r.id)
    gone = [o.label or o.id.replace("_", " ") for o in was.fp.rooms if o.id not in f.rooms]
    joined = {r for w in wishes if w.do == "join" for r in w.rooms}
    if gone and not all(o.id in joined for o in was.fp.rooms if o.id not in f.rooms):
        changes.append(f"Gone: {', '.join(gone)}")

    built, down = _wall_change(was.fp, t.fp)
    walls = [f"{m:.1f} m of wall {what}" for m, what in ((built.length, "to build"), (down.length, "to take down")) if m > 0.15]
    if walls:
        changes.append(", ".join(walls))
    for kind in ("door", "window"):
        def places(fp):
            return [SPoint((o.start.x + o.end.x) / 2, (o.start.y + o.end.y) / 2) for o in fp.openings if o.kind == kind]  # noqa: B023
        a, b = places(was.fp), places(t.fp)
        new = sum(all(p.distance(q) > 0.1 for q in a) for p in b)
        shut = sum(all(p.distance(q) > 0.1 for q in b) for p in a)
        parts = [f"{n} {kind}{'s' if n != 1 else ''} {what}" for n, what in
                 ((min(new, shut), "moved"), (new - min(new, shut), "added"), (shut - min(new, shut), "closed")) if n]
        if parts:
            changes.append(", ".join(parts))

    notes = []
    area = {r.id: r.area_m2 for r in t.fp.rooms}
    for i, w in enumerate(wishes):
        if w.do in ("bigger", "smaller") and _missed(t, w, i, was) > 0.1 and w.rooms[0] in area and (w.to_m2 or w.by_m2):
            notes.append(f"{_cap(_of(t.fp, w.rooms[0]))} gets to {area[w.rooms[0]]:.1f} m², not all you asked for.")
    for key, (_, said) in issues.items():
        if key not in was.issues:
            notes.append(_cap(said) + ".")
    wet = [f.type[r] for r in f.rooms if f.group[r] in {"wet", "kitchen"} and was.f.group.get(r) not in {"wet", "kitchen"}]
    if wet:
        notes.append(f"Water and drains are needed for the new {' and '.join(k if k == 'WC' else k.lower() for k in wet)}.")
    if down.length > 0.15:
        notes.append("Walls are moved or taken down. An engineer must check that they do not carry the house.")
    title = "; ".join(words if i == 0 else words[:1].lower() + words[1:] if not words.startswith("WC") else words
                      for i, (words, _) in enumerate(t.moves))
    return Version(title, changes, notes, rooms, t.fp, round(score, 2), {"built": _strokes(built), "down": _strokes(down)})


def propose(fp: NormalizedFloorplan, wishes: list[Wish], limit: int = LIMIT) -> list[Version]:
    """The best versions, best first. Raises WishError, with the reason, when there are none."""
    if not fp.rooms:
        raise WishError("This plan has no rooms to change.")
    was = _Before(fp)
    keep = {r for w in wishes if w.do == "keep" for r in w.rooms}
    todo = [w for w in wishes if w.do != "keep"]
    # First what frees or fixes space, then new rooms, then sizes.
    first = {"join": 0, "remove": 0, "become": 1, "swap": 1, "add": 2, "smaller": 3, "bigger": 4}
    todo.sort(key=lambda w: first[w.do])
    if not todo:
        raise WishError("What should change? Say it like: a bigger kitchen and a second bathroom.")
    named = {r for w in todo if w.do in ("bigger", "become", "swap") for r in w.rooms}

    beam = [_Try(fp)]
    undone: list[str] = []
    done: list[Wish] = []
    for n, wish in enumerate(todo):
        until = time.monotonic() + PATIENCE_S / len(todo)
        found: list[tuple[float, _Try, Facts, dict]] = []
        why: list[str] = []
        most: list[float] = []
        fixed = keep | ((named - set(wish.rooms)) if wish.do in ("add", "bigger", "remove") else set())
        for fixed_now in ([fixed, keep] if fixed != keep else [keep]):     # rooms of other wishes only if need be
            for t in beam:
                for new in _ways(t, wish, was, fixed_now | (set(t.made.values()) if wish.do == "add" else set()), len(done), why):
                    f = new.facts or Facts(new.fp)
                    bad = _broken(f, was)
                    if bad:
                        why.append(bad)
                        continue
                    if wish.do in ("bigger", "smaller") and _missed(new, wish, len(done), was) > (0.5 if wish.to_m2 or wish.by_m2 else 0.8):
                        most.append(f.area(wish.rooms[0]))
                        continue
                    found.append((*_score(new, f, was, [*done, wish]), new, f))
                    if time.monotonic() > until:
                        break
            if found:
                break
        if not found:
            what = wish.words(beam[0].fp)
            if most:
                size = (max if wish.do == "bigger" else min)(most)
                reason = (f"The {'most' if wish.do == 'bigger' else 'least'} I could make {_of(beam[0].fp, wish.rooms[0])} is {size:.0f} m².")
                hint = " Try a size nearer to that, or open up two rooms."
            else:
                reason = f"{_cap(max(sorted(set(why)), key=why.count).rstrip('.'))}." if why else ""
                hint = " Try another wish or another size."
            if done or n + 1 < len(todo):
                undone.append(f"Not done: {what}. {reason}".strip())
                continue
            before = " ".join(undone)
            raise WishError(f"{before} {reason}{hint}".strip() if most else f"{before} I found no good way to get {what}. {reason}{hint}".strip())
        done.append(wish)
        found.sort(key=lambda x: x[0])
        best, ideas = [], {}
        for item in found:                              # different ideas, not the same one twice
            idea = frozenset(k for _, k in item[2].moves)
            if ideas.get(idea, 0) < 1:
                ideas[idea] = 1
                best.append(item)
        beam = [x[2] for x in best[:BEAM]]

    out: list[Version] = []
    for score, issues, t, f in best:
        v = _describe(t, f, was, done, issues, score)
        v.notes = undone + v.notes
        if all(v.title != o.title for o in out) and (not out or score < out[0].score + 6):
            out.append(v)
        if len(out) == limit:
            break
    return out
