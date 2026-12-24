"""Change the walls of a plan: move one, carve a new room out of a room, or
take the wall between two rooms away.

Every function works on a copy and gives back a new plan in which everything
still fits together: the rooms on both sides change shape, a wall that moves
only partly gets the short piece that closes the step, doors and windows go
with their wall, and an opening that a new wall would cut is taken out (the
search in app/analysis/redesign.py puts a new one in). Stairs and sanitary
fixtures are never moved; a change that needs that is refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, MultiPolygon, Point as SPoint, Polygon
from shapely.geometry.polygon import orient

from app.models import NormalizedFloorplan, Point, Room, Wall

NEAR_M = 0.5          # the thickest wall between two rooms (as in improve.py)
MIN_SHARED_M = 0.8    # a shorter piece of wall is not worth moving
CLEAR_M = 0.6         # what a wall must leave free in front of it
DEFAULT_T = 0.15
SLIDE_M = 0.8         # how far a door or window may shift to make way


class ReshapeError(ValueError):
    """The change does not work on this plan. The text is for people."""


@dataclass(frozen=True)
class Shared:
    """A straight wall between two rooms, seen from `grow` towards `shrink`."""
    grow: str
    shrink: str
    at: tuple[float, float]       # start, on the face in `grow`
    along: tuple[float, float]
    towards: tuple[float, float]
    length: float
    gap: float                    # face to face
    ends: tuple[float, float]     # the centre lines of the walls it runs between

    def xy(self, u: float, v: float) -> tuple[float, float]:
        return (self.at[0] + u * self.along[0] + v * self.towards[0],
                self.at[1] + u * self.along[1] + v * self.towards[1])

    def uv(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.at[0], y - self.at[1]
        return dx * self.along[0] + dy * self.along[1], dx * self.towards[0] + dy * self.towards[1]

    def box(self, u0: float, u1: float, v0: float, v1: float) -> Polygon:
        return Polygon([self.xy(u0, v0), self.xy(u1, v0), self.xy(u1, v1), self.xy(u0, v1)])


# --- small helpers -----------------------------------------------------------------

def copy(fp: NormalizedFloorplan) -> NormalizedFloorplan:
    """A copy whose parts can be given new values (points are never changed in place)."""
    lists = {k: [x.model_copy() if hasattr(x, "model_copy") else x for x in getattr(fp, k)]
             for k in ("walls", "rooms", "openings", "stairs", "fixtures", "cabinets", "assumptions", "corrections", "exits", "warnings")}
    return fp.model_copy(update=lists)


def shape(room: Room) -> Polygon:
    poly = Polygon([(p.x, p.y) for p in room.polygon])
    return poly if poly.is_valid else _whole(poly.buffer(0))


def _whole(geom) -> Polygon:
    if isinstance(geom, MultiPolygon):
        return max(geom.geoms, key=lambda g: g.area)
    return geom if geom.geom_type == "Polygon" else Polygon()


def _one_piece(geom, what: str) -> Polygon:
    """The polygon, unless the change tore it apart (slivers are dropped)."""
    parts = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and g.area > 0.05]
    if len(parts) != 1:
        raise ReshapeError(f"It would cut {what} in two." if parts else f"Nothing would be left of {what}.")
    return parts[0].simplify(0.01)


def _reshape(room: Room, poly: Polygon) -> None:
    room.area_m2 = round(room.area_m2 + poly.area - shape(room).area, 2)   # keeps a measured area's own offset
    room.polygon = [Point(x=round(x, 4), y=round(y, 4)) for x, y in poly.exterior.coords[:-1]]


def _line(o) -> LineString:
    return LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])


def _direction(o) -> tuple[float, float]:
    dx, dy = o.end.x - o.start.x, o.end.y - o.start.y
    n = math.hypot(dx, dy) or 1.0
    return dx / n, dy / n


def _parallel(o, along, slack: float = 0.05) -> bool:
    d = _direction(o)
    return abs(d[0] * along[1] - d[1] * along[0]) < slack


def _point(xy) -> Point:
    return Point(x=round(xy[0], 4), y=round(xy[1], 4))


def name(fp: NormalizedFloorplan, rid: str) -> str:
    label = next(r.label for r in fp.rooms if r.id == rid)
    if not label:
        return rid.replace("_", " ")
    label = label if label.startswith("WC") else label.lower()
    return label if label[-1].isdigit() else f"the {label}"


def wall_thickness(fp: NormalizedFloorplan) -> float:
    """How thick a new inner wall is drawn: like the usual wall of this plan."""
    known = sorted(w.thickness_m for w in fp.walls if w.thickness_m)
    return min(max(known[len(known) // 2], 0.08), 0.2) if known else DEFAULT_T


# --- finding the walls between rooms ---------------------------------------------------

def _edges(poly: Polygon):
    """(start, unit direction, length) of each side, anticlockwise: the outside is on the right."""
    pts = list(orient(poly.simplify(0.05), 1.0).exterior.coords)
    for a, b in zip(pts, pts[1:]):
        n = math.dist(a, b)
        if n > 1e-6:
            yield a, ((b[0] - a[0]) / n, (b[1] - a[1]) / n), n


def shared_walls(fp: NormalizedFloorplan, grow: str, shrink: str) -> list[Shared]:
    """The straight stretches of wall between two rooms, longest first."""
    polys = {r.id: shape(r) for r in fp.rooms if r.id in (grow, shrink)}
    if len(polys) != 2 or polys[grow].distance(polys[shrink]) > NEAR_M:
        return []
    out = []
    for a, d, n in _edges(polys[grow]):
        towards = (d[1], -d[0])
        for b, e, m in _edges(polys[shrink]):
            if d[0] * e[0] + d[1] * e[1] > -0.998:      # the two faces look at each other
                continue
            rel = (b[0] - a[0], b[1] - a[1])
            gap = rel[0] * towards[0] + rel[1] * towards[1]
            if not -0.02 <= gap <= NEAR_M:
                continue
            u1 = rel[0] * d[0] + rel[1] * d[1]
            lo, hi = max(0.0, u1 - m), min(n, u1)
            if hi - lo < MIN_SHARED_M:
                continue
            s = Shared(grow, shrink, (a[0] + lo * d[0], a[1] + lo * d[1]), d, towards, hi - lo, max(gap, 0.0), (0, 0))
            out.append(Shared(**{**s.__dict__, "ends": (_end(fp, s, 0.0, -1), _end(fp, s, s.length, 1))}))
    return sorted(out, key=lambda s: -s.length)


def _end(fp: NormalizedFloorplan, s: Shared, u: float, sign: int) -> float:
    """Where the crossing wall at this end of the stretch has its centre line."""
    found = []
    for w in fp.walls:
        if not _parallel(w, s.towards, 0.17):
            continue
        (u0, v0), (u1, v1) = s.uv(w.start.x, w.start.y), s.uv(w.end.x, w.end.y)
        if max(v0, v1) < -0.3 or min(v0, v1) > s.gap + 0.3:
            continue
        off = ((u0 + u1) / 2 - u) * sign
        if -0.05 <= off <= 0.45:
            found.append(off)
    return u + sign * (max(min(found), 0.0) if found else wall_thickness(fp) / 2)


# --- walls and openings under a change ------------------------------------------------------

def _between(s: Shared, w: Wall) -> tuple[float, float] | None:
    """The part of wall `w` (in u) that stands in this stretch."""
    if not _parallel(w, s.along):
        return None
    (u0, v0), (u1, v1) = s.uv(w.start.x, w.start.y), s.uv(w.end.x, w.end.y)
    if not -0.08 <= (v0 + v1) / 2 <= s.gap + 0.08:
        return None
    lo, hi = max(min(u0, u1), s.ends[0]), min(max(u0, u1), s.ends[1])
    return (lo, hi) if hi - lo > 0.05 else None


def _take_out(fp: NormalizedFloorplan, s: Shared, by: float | None) -> list[Wall]:
    """Cut the stretch out of the walls; with `by`, put it back that far on.
    Openings in it go along (or go). Returns the walls that were put back."""
    walls: list[Wall] = []
    pieces: dict[int, list[int]] = {}      # old wall -> what is left of it
    moved: dict[int, int] = {}             # old wall -> the piece that moved
    for i, w in enumerate(fp.walls):
        part = _between(s, w)
        if part is None:
            pieces[i] = [len(walls)]
            walls.append(w)
            continue
        (u0, v0), (u1, v1) = s.uv(w.start.x, w.start.y), s.uv(w.end.x, w.end.y)
        if u0 > u1:
            u0, v0, u1, v1 = u1, v1, u0, v0
        slope = (v1 - v0) / ((u1 - u0) or 1.0)
        at = lambda u, extra=0.0: _point(s.xy(u, v0 + (u - u0) * slope + extra))  # noqa: B023, E731
        pieces[i] = []
        for lo, hi in ((u0, part[0]), (part[1], u1)):
            if hi - lo > 0.05:
                pieces[i].append(len(walls))
                walls.append(Wall(start=at(lo), end=at(hi), thickness_m=w.thickness_m))
        if by is not None:
            moved[i] = len(walls)
            walls.append(Wall(start=at(part[0], by), end=at(part[1], by), thickness_m=w.thickness_m))

    openings = []
    for o in fp.openings:
        (u0, v0), (u1, v1) = s.uv(o.start.x, o.start.y), s.uv(o.end.x, o.end.y)
        lo, hi = sorted((u0, u1))
        inside = min(hi, s.ends[1]) - max(lo, s.ends[0])
        if _parallel(o, s.along, 0.1) and -0.15 <= (v0 + v1) / 2 <= s.gap + 0.15 and inside > 0.05:
            if by is None or inside < 0.98 * (hi - lo):
                continue
            o.start, o.end = _point(s.xy(u0, v0 + by)), _point(s.xy(u1, v1 + by))
            o.wall_index = moved.get(o.wall_index, next(iter(moved.values()), None))
        elif o.wall_index is not None:
            left = pieces.get(o.wall_index, [])
            if not left:
                continue
            o.wall_index = min(left, key=lambda i: _line(walls[i]).distance(_line(o).centroid))
        openings.append(o)
    fp.walls, fp.openings = walls, openings
    return [walls[i] for i in moved.values()]


def close(fp: NormalizedFloorplan, gone: list[int], also: list | None = None) -> None:
    """Wall up these openings: in some plans the wall itself has a gap there."""
    shut = [fp.openings[i] for i in gone]
    fp.openings = [o for i, o in enumerate(fp.openings) if i not in set(gone)]
    for o in shut + (also or []):
        line, bare = _line(o), _line(o)
        for w in fp.walls:
            if _parallel(w, _direction(o), 0.1):
                bare = bare.difference(_line(w).buffer(0.1))
        if bare.length > 0.1:
            beside = min((w for w in fp.walls if _parallel(w, _direction(o), 0.1)), key=lambda w: _line(w).distance(line), default=None)
            fp.walls.append(Wall(start=o.start, end=o.end, thickness_m=beside.thickness_m if beside else None))


def _clear_openings(fp: NormalizedFloorplan, new: list[Wall]) -> None:
    """Doors and windows a new wall runs into slide along their own wall, or
    go when there is no room for them beside it."""
    def runs_into(o, walls) -> bool:
        return any(not _parallel(o, _direction(w), 0.5)
                   and _line(o).distance(_line(w)) < (w.thickness_m or DEFAULT_T) / 2 + 0.02 for w in walls)

    gone, left = [], []
    for i, o in enumerate(fp.openings):
        if not runs_into(o, new):
            continue
        near = [w for w in fp.walls if _line(w).distance(_line(o)) < SLIDE_M + 0.5]
        others = [_line(p) for p in fp.openings if p is not o]
        to = next((x for x in _slid(fp, o) if not runs_into(x, near) and all(_line(x).distance(p) > 0.1 for p in others)), None)
        if to is None:
            gone.append(i)
        else:
            left.append(o)
            fp.openings[i] = to
    close(fp, gone, also=left)


def _slid(fp: NormalizedFloorplan, o):
    """The opening a little further along its wall, nearest places first."""
    if o.wall_index is None:
        return
    d, wall = _direction(o), _line(fp.walls[o.wall_index]).buffer(0.02)
    for i in range(1, int(SLIDE_M / 0.02) + 1):
        for by in (0.02 * i, -0.02 * i):
            start = (o.start.x + by * d[0], o.start.y + by * d[1])
            end = (o.end.x + by * d[0], o.end.y + by * d[1])
            if wall.contains(LineString([start, end])):
                yield o.model_copy(update={"start": _point(start), "end": _point(end)})


def _things(fp: NormalizedFloorplan) -> None:
    """Note again which room each stair, fixture and wardrobe is in; drop
    doubts that point at numbers which may have changed."""
    polys = {r.id: shape(r) for r in fp.rooms}
    for item in [*fp.stairs, *fp.cabinets, *fp.fixtures]:
        at = SPoint(item.center.x, item.center.y) if hasattr(item, "center") else Polygon([(p.x, p.y) for p in item.polygon]).centroid
        inside = next((rid for rid, p in polys.items() if p.contains(at)), None)
        item.room_id = inside or (item.room_id if item.room_id in polys else None)
    fp.assumptions = [a for a in fp.assumptions if a.target in polys and (a.op or {}).get("op") in (None, "set_label")]
    fp.exits = [e for e in fp.exits if e in polys]


def _keep_clear(fp: NormalizedFloorplan, zone: Polygon) -> None:
    for stair in fp.stairs:
        if Polygon([(p.x, p.y) for p in stair.polygon]).intersection(zone).area > 0.02:
            raise ReshapeError("A stair is in the way.")
    for f in fp.fixtures:
        if zone.buffer(f.size_m / 2).contains(SPoint(f.center.x, f.center.y)):
            raise ReshapeError("A toilet, basin or bath is in the way.")


# --- the three changes ---------------------------------------------------------------------------

def push(fp: NormalizedFloorplan, s: Shared, by: float) -> NormalizedFloorplan:
    """Move the wall `by` metres: `s.grow` gets bigger, `s.shrink` smaller."""
    fp = copy(fp)
    rooms = {r.id: r for r in fp.rooms}
    grow, shrink = shape(rooms[s.grow]), shape(rooms[s.shrink])
    free = s.box(0.05, s.length - 0.05, s.gap + 0.02, s.gap + by + CLEAR_M)
    if free.difference(shrink).area > 0.02 * free.area:
        raise ReshapeError(f"There is not enough of {name(fp, s.shrink)} to move that wall so far.")
    _keep_clear(fp, s.box(s.ends[0], s.ends[1], 0.0, s.gap + by))

    left = s.length - s.ends[1]
    small = _one_piece(shrink.difference(s.box(2 * s.ends[0], s.length - 2 * left, -0.1, s.gap + by)), name(fp, s.shrink))
    big = _one_piece(grow.union(s.box(0.0, s.length, -0.02, by)), name(fp, s.grow))

    back = _take_out(fp, s, by)
    if not back:
        raise ReshapeError(f"No wall was read between {name(fp, s.grow)} and {name(fp, s.shrink)}.")
    centre = sum(s.uv(w.start.x, w.start.y)[1] for w in back) / len(back) - by
    steps = []
    for u in s.ends:       # close the step, where no wall runs on already
        step = LineString([s.xy(u, centre), s.xy(u, centre + by)])
        bare = step
        for w in fp.walls:
            if _parallel(w, s.towards, 0.17):
                bare = bare.difference(_line(w).buffer(0.12))
        if bare.length > min(0.1, by / 2):
            steps.append(Wall(start=_point(step.coords[0]), end=_point(step.coords[1]), thickness_m=back[0].thickness_m))
    fp.walls.extend(steps)
    _clear_openings(fp, [*back, *steps])

    _reshape(rooms[s.grow], big)
    _reshape(rooms[s.shrink], small)
    zone = s.box(s.ends[0], s.ends[1], -0.15, s.gap + by)
    kept = []
    for c in fp.cabinets:      # a wardrobe against that wall goes with it
        poly = Polygon([(p.x, p.y) for p in c.polygon])
        if poly.intersection(zone).area > 0.01:
            c.polygon = [Point(x=p.x + by * s.towards[0], y=p.y + by * s.towards[1]) for p in c.polygon]
            poly = Polygon([(p.x, p.y) for p in c.polygon])
            if max(poly.intersection(big).area, poly.intersection(small).area) < 0.85 * poly.area:
                continue
        kept.append(c)
    fp.cabinets = kept
    _things(fp)
    return fp


def _half_plane(a, b, shift: float, reach: float = 500.0) -> Polygon:
    """Everything left of a->b, `shift` metres further in."""
    n = math.dist(a, b)
    d = ((b[0] - a[0]) / n, (b[1] - a[1]) / n)
    left = (-d[1], d[0])
    p = (a[0] + shift * left[0], a[1] + shift * left[1])
    return Polygon([(p[0] + u * d[0] + v * left[0], p[1] + u * d[1] + v * left[1])
                    for u, v in ((-reach, 0), (reach, 0), (reach, reach), (-reach, reach))])


def carve(fp: NormalizedFloorplan, room_id: str, box, label: str) -> tuple[NormalizedFloorplan, str]:
    """Turn the part of a room inside `box` (x0, y0, x1, y1, or a rectangle at
    any angle) into a room of its own. Sides of the box outside the room are
    where walls stand already; the others become new walls."""
    fp = copy(fp)
    room = next(r for r in fp.rooms if r.id == room_id)
    poly, t = shape(room), wall_thickness(fp)
    if not isinstance(box, Polygon):
        x0, y0, x1, y1 = box
        box = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    corners = list(orient(box, 1.0).exterior.coords)
    sides = []
    for a, b in zip(corners, corners[1:]):
        inside = LineString([a, b]).intersection(poly)
        if inside.length > 0.3:
            if inside.geom_type != "LineString":
                raise ReshapeError(f"A straight wall does not fit there in {name(fp, room_id)}.")
            sides.append((a, b, inside))
    if not sides:
        raise ReshapeError(f"That is all of {name(fp, room_id)}.")

    part, taken = poly, Polygon([(-500, -500), (500, -500), (500, 500), (-500, 500)])
    for a, b, _ in sides:
        part = part.intersection(_half_plane(a, b, t / 2))
        taken = taken.intersection(_half_plane(a, b, -t / 2))
    part = _one_piece(part, "the new room")
    rest = _one_piece(poly.difference(taken), name(fp, room_id))

    new = []
    for a, b, inside in sides:
        ends = [inside.coords[0], inside.coords[-1]]
        if math.dist(ends[0], a) > math.dist(ends[1], a):
            ends.reverse()
        n = math.dist(a, b)
        d = ((b[0] - a[0]) / n, (b[1] - a[1]) / n)
        for i, (corner, sign) in enumerate(((a, -1), (b, 1))):
            meets = math.dist(ends[i], corner) < 1e-6      # the next new wall starts here
            ends[i] = corner if meets else _reach(fp, ends[i], (sign * d[0], sign * d[1]), t)
        new.append(Wall(start=_point(ends[0]), end=_point(ends[1]), thickness_m=round(t, 3)))
    for w in new:
        _keep_clear(fp, _line(w).buffer(t / 2, cap_style=2))
    solid = [_line(w).buffer(t / 2, cap_style=2) for w in new]
    fp.cabinets = [c for c in fp.cabinets
                   if all(Polygon([(p.x, p.y) for p in c.polygon]).intersection(s).area < 0.01 for s in solid)]
    fp.walls.extend(new)
    _clear_openings(fp, new)

    _reshape(room, rest)
    used = {r.id for r in fp.rooms}
    made = next(f"room_{i}" for i in range(len(used) + 1000) if f"room_{i}" not in used)
    fp.rooms.append(Room(id=made, label=label, label_source="human", label_confidence=1.0, label_reason="added by a redesign",
                         area_m2=round(part.area, 2),
                         polygon=[_point(p) for p in part.exterior.coords[:-1]]))
    _things(fp)
    return fp, made


def _reach(fp: NormalizedFloorplan, end, d, t: float) -> tuple[float, float]:
    """Run a new wall on to the centre line of the wall it meets."""
    ray = LineString([(end[0] - 0.05 * d[0], end[1] - 0.05 * d[1]), (end[0] + 0.45 * d[0], end[1] + 0.45 * d[1])])
    far = []
    for w in fp.walls:
        hit = ray.intersection(_line(w))
        if hit.geom_type == "Point":
            far.append(max((hit.x - end[0]) * d[0] + (hit.y - end[1]) * d[1], 0.0))
    on = min(far) if far else t / 2
    return end[0] + on * d[0], end[1] + on * d[1]


def join(fp: NormalizedFloorplan, keep: str, other: str, label: str | None = None) -> NormalizedFloorplan:
    """Take the wall between two rooms away; `keep` becomes both."""
    walls = shared_walls(fp, keep, other)
    if not walls:
        a = name(fp, keep)
        raise ReshapeError(f"{a[0].upper()}{a[1:]} is not next to {name(fp, other)}.")
    fp = copy(fp)
    rooms = {r.id: r for r in fp.rooms}
    whole = shape(rooms[keep]).union(shape(rooms[other]))
    for s in walls:
        whole = whole.union(s.box(0.0, s.length, -0.02, s.gap + 0.02))
        _take_out(fp, s, None)
    room = rooms[keep]
    room.area_m2 = round(room.area_m2 + rooms[other].area_m2 - shape(rooms[other]).area, 2)
    _reshape(room, _one_piece(whole, "the new room"))
    if label:
        room.label, room.label_source, room.label_confidence, room.label_reason = label, "human", 1.0, "set by a redesign"
    fp.exits = list(dict.fromkeys(keep if e == other else e for e in fp.exits))
    fp.rooms = [r for r in fp.rooms if r.id != other]
    _things(fp)
    return fp
