"""Double-line DXF walls read as solid material.

Offices draw a wall as two faces, or as several leaves (brick, insulation, block) with a few
millimetres between them. Here the thin faces between those lines become one solid shape. Its
free ends face each other across the doorways, whatever the layers are called; the drawing's
swings, glazing, tags (D1, W3) and size codes (2668, 5050) say what each opening is. Rooms are
the spaces the solid encloses once the openings are shut.

All coordinates are metres. `read_solid` returns None for single-line drawings.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

WALL_MAX_M = 0.56          # wider than this is a closet or a shaft, not a wall
THICK_MAX_M = 0.9          # unless the drawing outlines its rooms and this is in none of them
LEAF_GAP_M = 0.08          # leaves of one wall lie closer than this
HAIRLINE_M = 0.03          # walls that miss each other by twice this at a corner still close a room
SOLID_SHARE = 0.5          # this much of the wall lines must bound a wall
GAP_MIN_M, GAP_MAX_M = 0.3, 6.2
BARE_GAP_M = (0.6, 1.3)    # a gap nothing explains is a doorway in this range
TAG_ALONG_M, TAG_AWAY_M = 0.35, 1.0
CODE_AWAY_M = 1.2
MIN_ROOM_M2, MIN_ROOM_WIDTH_M = 1.0, 0.4

TAG = re.compile(r"^(?:(?P<garage>GD)|(?P<door>DR?|SD|FD)|(?P<window>W|WD|WIN))[-. ]?\d*[a-z]?$", re.I)
SIZE_CODE = re.compile(r"^(\d{1,2})(\d)(\d)(\d)(?!\d)")


@dataclass
class Text:
    value: str
    x: float               # its middle, roughly
    y: float
    height: float = 0.0
    at: tuple[float, float] | None = None      # where it was put


@dataclass
class Gap:
    a: tuple[float, float]             # on the centre line, end to end
    b: tuple[float, float]
    shape: Polygon
    mutual: bool = False               # two wall ends that face each other
    boxed: bool = False                # drawn as a box (a lintel)
    kind: str | None = None
    sure: float = 1.0

    @property
    def width(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def middle(self) -> tuple[float, float]:
        return (self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2

    def offset(self, x: float, y: float) -> tuple[float, float]:
        """How far a point is from the middle: along the wall, and away from it."""
        ux, uy = (self.b[0] - self.a[0]) / self.width, (self.b[1] - self.a[1]) / self.width
        dx, dy = x - self.middle[0], y - self.middle[1]
        return abs(dx * ux + dy * uy), abs(dy * ux - dx * uy)


@dataclass
class Solid:
    walls: Polygon                     # the wall material, a (multi)polygon
    gaps: list[Gap]
    rooms: list[Polygon]
    lines: list[tuple] = field(default_factory=list)      # single-line partitions inside
    thickest: float = WALL_MAX_M


def thin(shape) -> bool:
    return shape.buffer(-WALL_MAX_M / 2).is_empty


def _parts(shape) -> list[Polygon]:
    return [p for p in getattr(shape, "geoms", [shape]) if p.geom_type == "Polygon" and not p.is_empty]


def _caps(segs) -> list[LineString]:
    """Lines that close a wall whose two faces just stop at a doorway."""
    ends = {}
    for a, b in segs:
        for p, q in ((a, b), (b, a)):
            ends.setdefault((round(p[0], 4), round(p[1], 4)), []).append((p, q))
    free = []
    for hits in ends.values():
        if len(hits) == 1:
            p, q = hits[0]
            n = math.dist(p, q)
            free.append((p, ((p[0] - q[0]) / n, (p[1] - q[1]) / n)))
    near = {}
    for i, (p, u) in enumerate(free):
        best = None
        for j, (q, v) in enumerate(free):
            d = math.dist(p, q)
            if i == j or not 0.04 <= d <= WALL_MAX_M or u[0] * v[0] + u[1] * v[1] < 0.99:
                continue
            if abs((q[0] - p[0]) * u[0] + (q[1] - p[1]) * u[1]) > 0.1 * d:
                continue
            if best is None or d < best[0]:
                best = (d, j)
        if best:
            near[i] = best[1]
    return [LineString([free[i][0], free[j][0]]) for i, j in near.items() if i < j and near.get(j) == i]


def _boxes(aux) -> list[Polygon]:
    """Closed thin rectangles on an opening or lintel layer: the opening itself."""
    out = []
    for pts in aux:
        if len(pts) not in (4, 5) or (len(pts) == 5 and math.dist(pts[0], pts[-1]) > 1e-3):
            continue
        shape = Polygon(pts)
        if not shape.is_valid or shape.area < 1e-4:
            continue
        rect = shape.minimum_rotated_rectangle
        c = list(rect.exterior.coords)
        short, long = sorted((math.dist(c[0], c[1]), math.dist(c[1], c[2])))
        if shape.area > 0.95 * rect.area and 0.06 <= short <= WALL_MAX_M and GAP_MIN_M <= long <= GAP_MAX_M:
            out.append(shape)
    return out


def _wall_faces(segs, aux, boxes, known=()) -> tuple[list[Polygon], float]:
    """The thin faces of the wall linework, and the share of that linework they explain."""
    drawn = [LineString(s) for s in segs]
    extra = [LineString(p) for p in aux if len(p) >= 2 and LineString(p).length > 1e-6]
    ink = unary_union([set_precision(g, 1e-4) for g in drawn + extra + _caps(segs)])
    on_wall = unary_union(drawn).buffer(0.002)
    openings = unary_union(boxes).buffer(0.01) if boxes else None
    faces, named = [], unary_union(list(known)) if known else None
    fronts = []                                        # the long sides of the openings
    for b in boxes:
        g = _box_gap(b)
        c = list(b.minimum_rotated_rectangle.exterior.coords)
        fronts += [LineString([c[i], c[i + 1]]) for i in range(4) if math.dist(c[i], c[i + 1]) > 0.9 * g.width]
    fronts = unary_union(fronts).buffer(0.01) if fronts else None
    for f in polygonize(ink):
        if f.area < 1e-5:
            continue
        if not thin(f) and (named is None or not f.buffer(-THICK_MAX_M / 2).is_empty
                            or f.intersection(named).area > 0.05 * f.area):
            continue
        if openings is not None and openings.contains(f.representative_point()):
            continue
        if fronts is not None and not f.buffer(-0.2).is_empty and f.exterior.intersection(fronts).length > GAP_MIN_M:
            continue                                   # a shallow closet: one goes in through its long side
        if f.exterior.intersection(on_wall).length >= 0.35 * f.exterior.length:
            faces.append(f)
    if not faces:
        return [], 0.0
    edges = unary_union([f.boundary for f in faces]).buffer(0.002)
    total = sum(g.length for g in drawn)
    return faces, sum(g.intersection(edges).length for g in drawn) / max(total, 1e-9)


def _box_gap(shape: Polygon) -> Gap:
    c = list(shape.minimum_rotated_rectangle.exterior.coords)
    if math.dist(c[0], c[1]) > math.dist(c[1], c[2]):
        c = c[1:]
    mid = lambda p, q: ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)  # noqa: E731
    return Gap(mid(c[0], c[1]), mid(c[2], c[3]), shape, boxed=True)


def _free_ends(walls):
    """(corner, corner, outward direction, deep) of every wall end: a short edge between two outer
    corners. The side of a short pier looks the same, but it is not deep."""
    for part in _parts(walls):
        for ring in (part.exterior, *part.interiors):
            pts = list(ring.simplify(0.003).coords)[:-1]
            n = len(pts)
            for i in range(n):
                z, a, b, c = (pts[(i + k) % n] for k in (-1, 0, 1, 2))
                size = math.dist(a, b)
                if not 0.04 <= size <= WALL_MAX_M + 0.05:
                    continue
                u = ((b[1] - a[1]) / size, -(b[0] - a[0]) / size)
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if part.contains(Point(mid[0] + u[0] * 0.005, mid[1] + u[1] * 0.005)):
                    u = (-u[0], -u[1])
                back = lambda p, q: ((q[0] - p[0]) * u[0] + (q[1] - p[1]) * u[1]) / max(math.dist(p, q), 1e-9)  # noqa: B023, E731
                deep = max(math.dist(a, z), math.dist(b, c)) >= 0.8 * size
                if back(a, z) < -0.9 and back(b, c) < -0.9:
                    yield a, b, u, deep


def _gaps(walls) -> list[Gap]:
    """From each wall end straight ahead to the next wall."""
    ends = list(_free_ends(walls))
    out: list[Gap] = []
    for a, b, u, deep in ends:
        size, mid = math.dist(a, b), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        s = 0.4
        p, q = ((mid[0] + (e[0] - mid[0]) * 2 * s, mid[1] + (e[1] - mid[1]) * 2 * s) for e in (a, b))
        near, far = 0.01, GAP_MAX_M
        ahead = Polygon([(p[0] + u[0] * near, p[1] + u[1] * near), (q[0] + u[0] * near, q[1] + u[1] * near),
                         (q[0] + u[0] * far, q[1] + u[1] * far), (p[0] + u[0] * far, p[1] + u[1] * far)])
        hit = ahead.intersection(walls)
        if hit.is_empty:
            continue
        reach = min((x - mid[0]) * u[0] + (y - mid[1]) * u[1]
                    for part in _parts(hit) for x, y in part.exterior.coords) if _parts(hit) else math.inf
        if not GAP_MIN_M <= reach <= GAP_MAX_M:
            continue
        end = (mid[0] + u[0] * reach, mid[1] + u[1] * reach)
        shape = Polygon([a, b, (b[0] + u[0] * reach, b[1] + u[1] * reach), (a[0] + u[0] * reach, a[1] + u[1] * reach)])
        facing = [(deep2, math.dist(c, d)) for c, d, v, deep2 in ends if v[0] * u[0] + v[1] * u[1] < -0.99
                  and Point(end).distance(LineString([c, d])) < 0.02 + 0.3 * size]
        mutual = any((deep or deep2) and (deep and deep2 or abs(size - size2) < 0.2 * size) for deep2, size2 in facing)
        if not deep and not mutual:
            continue
        gap = Gap(mid, end, shape, mutual)
        if not any(_same(gap, o) for o in out):
            out.append(gap)
    return out


def _same(g: Gap, o: Gap) -> bool:
    return g.shape.intersection(o.shape).area > 0.5 * min(g.shape.area, o.shape.area) and \
        abs(g.width - o.width) < 0.3 * max(g.width, o.width)


def size_code(text: str) -> tuple[float, str] | None:
    """'2668' -> (0.762 m, 'door'), '5050 XO' -> (1.524 m, 'window'): feet and inches, wide then high."""
    m = SIZE_CODE.match(text.strip())
    if not m:
        return None
    wide, high = int(m[1]) + int(m[2]) / 12, int(m[3]) + int(m[4]) / 12
    if not (1.0 <= wide <= 20 and 1.0 <= high <= 10):
        return None
    return wide * 0.3048, "door" if high >= 6.5 else "window"


def _explain(gaps: list[Gap], elements, texts: list[Text], codes: bool) -> list:
    """Say what each gap is. Every hint speaks for one gap only. Returns the elements left over."""
    def give(hint_kind, cost_of, sure=1.0):
        best = min(((c, n) for n, g in enumerate(gaps) if (c := cost_of(g)) is not None and g.kind in (None, hint_kind)),
                   default=None)
        if best is None:
            return False
        if gaps[best[1]].kind is None:
            gaps[best[1]].kind, gaps[best[1]].sure = hint_kind, sure
        return True

    left = []
    for element in elements:
        ink = unary_union([LineString(p) for p in element["lines"]])
        long = max(ink.bounds[2] - ink.bounds[0], ink.bounds[3] - ink.bounds[1])

        def fits(g, ink=ink, long=long, arcs=element["arcs"]):
            for hinge, pts in arcs:                    # the leaf is as long as the doorway is wide
                r = math.dist(hinge, pts[0])
                at = min(Point(hinge).distance(Point(e)) for e in (g.a, g.b))
                if at < 0.4 and min(abs(g.width - r), abs(g.width - 2 * r)) < 0.2 + 0.1 * r:
                    return at + abs(g.width - r)
            if arcs and not ink.intersects(g.shape):
                return None
            inside = ink.intersection(g.shape.buffer(0.1))
            if inside.is_empty:
                return None
            cover = max(inside.bounds[2] - inside.bounds[0], inside.bounds[3] - inside.bounds[1])
            if cover < 0.4 * g.width or cover < 0.4 * long:
                return None
            return 1.0 + g.width - cover
        if not give(element["kind"], fits):
            left.append(element)

    if codes:
        pairs = []
        for t in texts:
            code = size_code(t.value)
            if code:
                for n, g in enumerate(gaps):
                    away = g.shape.distance(Point(t.x, t.y))
                    if abs(g.width - code[0]) < 0.07 and away < CODE_AWAY_M:
                        pairs.append((away, id(t), n, code[1]))
        said, heard = set(), set()
        for _, t, n, kind in sorted(pairs):
            if t in said or n in heard:
                continue
            said.add(t)
            heard.add(n)
            if gaps[n].kind is None or not elements:
                gaps[n].kind = kind
            elif gaps[n].kind == "door" and kind == "window":
                continue                               # a swing is drawn: it is a door
            else:
                gaps[n].kind = kind
    return left


def _drawn_over(elements, walls) -> tuple[list[Gap], list]:
    """Windows drawn on top of a wall that runs on under them, and the elements that are not."""
    over, left = [], []
    for element in elements:
        rect = unary_union([LineString(p) for p in element["lines"]]).minimum_rotated_rectangle
        if element["arcs"] or rect.geom_type != "Polygon" or not thin(rect) or rect.distance(walls) > 0.03:
            left.append(element)
            continue
        gap = _box_gap(rect)
        if not GAP_MIN_M <= gap.width <= GAP_MAX_M:
            left.append(element)
            continue
        gap = _through(gap, walls)
        gap.kind, gap.sure = element["kind"], 0.8
        if not any(_same(gap, o) for o in over):
            over.append(gap)
    return over, left


def _tags(texts):
    for t in texts:
        m = TAG.match(t.value.strip())
        if m:
            yield t, "window" if m["window"] else "door"


def _by_tag(gaps: list[Gap], faces, walls, texts) -> list[Gap]:
    """Tags name gaps nothing else explained; a window tag may also stand at a piece of wall
    (a window above the height the plan is cut at)."""
    extra = []
    for t, kind in _tags(texts):
        near = []
        for g in gaps + extra:
            along, away = g.offset(t.x, t.y)
            if along < TAG_ALONG_M and away < TAG_AWAY_M:
                near.append((away + along, g))
        if near:
            best = min(near, key=lambda n: n[0])[1]
            best.kind = best.kind or kind
            continue
        if kind != "window":
            continue
        for f in faces:
            rect = _box_gap(f.minimum_rotated_rectangle)
            if f.area < 0.95 * rect.shape.area or not 0.4 <= rect.width <= 4.0:
                continue
            along, away = rect.offset(t.x, t.y)
            if along < 0.15 and away < TAG_AWAY_M:
                near.append((away, rect))
        if near:
            extra.append(_through(min(near, key=lambda n: n[0])[1], walls))
    return extra


def _through(g: Gap, walls) -> Gap:
    """The same stretch across the whole thickness of the wall."""
    ux, uy = (g.b[0] - g.a[0]) / g.width, (g.b[1] - g.a[1]) / g.width
    mx, my = g.middle
    cut = LineString([(mx - uy, my + ux), (mx + uy, my - ux)]).intersection(walls)
    part = next((p for p in getattr(cut, "geoms", [cut]) if p.distance(Point(mx, my)) < 0.01), None)
    if part is None or part.length > WALL_MAX_M + 0.1:
        return g
    cx, cy = part.interpolate(0.5, normalized=True).coords[0]
    h, t = g.width / 2, part.length / 2
    a, b = (cx - ux * h, cy - uy * h), (cx + ux * h, cy + uy * h)
    shape = Polygon([(a[0] - uy * t, a[1] + ux * t), (b[0] - uy * t, b[1] + ux * t),
                     (b[0] + uy * t, b[1] - ux * t), (a[0] + uy * t, a[1] - ux * t)])
    return Gap(a, b, shape, boxed=True, kind="window", sure=0.8)


def _spaces(solid) -> list[Polygon]:
    x0, y0, x1, y1 = solid.bounds
    edge = box(x0 - 1, y0 - 1, x1 + 1, y1 + 1)
    out = []
    for p in _parts(edge.difference(solid.buffer(HAIRLINE_M, join_style=2))):
        p = p.buffer(HAIRLINE_M, join_style=2)
        if p.distance(edge.exterior) < 0.5 or p.area < MIN_ROOM_M2:
            continue
        if p.buffer(-MIN_ROOM_WIDTH_M / 2).is_empty:
            continue
        out.append(Polygon(p.simplify(0.002).exterior))
    return out


def read_solid(segs, aux=(), elements=(), texts=(), codes: bool = False, known=()) -> tuple[Solid, list] | None:
    """The plan, and the door/window elements no gap explains. `aux`: linework on opening and
    lintel layers. `codes`: size codes are feet and inches. `known`: rooms the drawing outlines."""
    segs = [s for s in segs if math.dist(*s) > 1e-6]
    if len(segs) < 4:
        return None
    boxes = _boxes(aux)
    faces, share = _wall_faces(segs, aux, boxes, known)
    if share < SOLID_SHARE:
        return None
    half = LEAF_GAP_M / 2
    walls = unary_union(faces).buffer(half, join_style=2).buffer(-half, join_style=2).simplify(0.002)
    walls = unary_union([Polygon(p.exterior, [r for r in p.interiors if not Polygon(r).buffer(-0.1).is_empty])
                         for p in _parts(walls)])                       # small cells where walls cross
    boxes = [b for b in boxes if b.distance(walls) < 0.03]
    if boxes:
        walls = walls.difference(unary_union(boxes))

    gaps = [_box_gap(b) for b in boxes]
    gaps = [g for n, g in enumerate(gaps) if not any(_same(g, o) for o in gaps[:n])]
    gaps += [g for g in _gaps(walls) if not any(_same(g, o) or g.shape.intersection(o.shape).area > 0.5 * o.shape.area
                                                for o in gaps)]
    left = _explain(gaps, list(elements), list(texts), codes)
    over, left = _drawn_over(left, walls)
    gaps = [g for g in gaps if g.kind or not any(o.shape.buffer(0.05).contains(Point(g.middle)) for o in over)]
    high = over + _by_tag(gaps + over, faces, walls, texts)
    if high:
        walls = walls.difference(unary_union([g.shape.buffer(1e-3, join_style=2) for g in high]))
        gaps += high
    for g in gaps:
        if g.kind is None and g.mutual and not g.boxed and BARE_GAP_M[0] <= g.width <= BARE_GAP_M[1]:
            g.kind, g.sure = "door", 0.5
    small = [g for g in gaps if g.kind is None and g.mutual and g.width < BARE_GAP_M[0]]
    kept = [g for g in gaps if g.kind or g.boxed]

    shut = unary_union([walls] + [g.shape.buffer(0.001, join_style=2) for g in kept + small])
    rooms = _spaces(shut)
    # Single lines on a wall layer are partitions inside the house; outside they are a porch or a deck.
    house = unary_union([shut, *rooms]).buffer(0.02).buffer(-0.12)
    loose = [s for s in segs if math.dist(*s) >= 0.3 and LineString(s).intersection(walls.buffer(0.06)).length
             < 0.3 * math.dist(*s) and house.contains(LineString(s).interpolate(0.5, normalized=True))
             and not any(LineString(s).within(g.shape.buffer(0.1)) for g in kept)]
    if loose:
        rooms = _spaces(unary_union([shut] + [LineString(s).buffer(0.01, cap_style=3) for s in loose]))
    # A small block standing alone outside is a post.
    outline = unary_union([shut, *rooms]).buffer(0.02)
    big = [p for p in _parts(outline) if max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) > 0.8]
    walls = unary_union([p for p in _parts(walls) if any(o.intersects(p) for o in big)])

    inside = unary_union([r.buffer(0.02) for r in rooms]) if rooms else Polygon()
    for g in kept:
        if g.kind is None:                             # a box without a swing, glass, tag or code
            mx, my = g.middle
            ux, uy = (g.b[0] - g.a[0]) / g.width, (g.b[1] - g.a[1]) / g.width
            both = all(inside.contains(Point(mx - s * uy, my + s * ux)) for s in (0.45, -0.45))
            g.kind, g.sure = ("door" if both else "window"), 0.7
    return Solid(walls, kept, rooms, loose, THICK_MAX_M if known else WALL_MAX_M), left
