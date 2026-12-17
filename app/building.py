"""Buildings with several floors: placing storeys over each other.

Each storey is an ordinary blueprint (its own plan, rooms, corrections). A
building lists them with heights, plus an offset per storey: drawings of
different floors rarely share an origin, so the offset moves a storey's plan
over the one below. This module does the plan-space work:

* `translate_floorplan`  - a copy of a plan moved by (dx, dy);
* `align_offset`         - the move that puts a storey over the one below:
                           stairs over stairs when both have them, otherwise
                           the outlines overlapping the most;
* `split_floorplan`      - one drawing that shows several floors side by
                           side (common on sale plans) cut into one plan per floor.

Pure geometry: no HTTP, no LLM.
"""
from __future__ import annotations

from shapely.geometry import LineString, Point as SPoint, Polygon
from shapely.ops import unary_union

from app.models import NormalizedFloorplan, Point

MIN_FLOOR_AREA_M2 = 20.0   # a cluster smaller than this is not a floor (a shed, a legend)
MIN_FLOOR_ROOMS = 2
CLUSTER_GAP_M = 0.6        # plans further apart than this are separate drawings
STAIR_PREFERENCE = 0.05    # take the stair match unless an outline match beats it by this


# --- moving plans -------------------------------------------------------------
def _move(p: Point, dx: float, dy: float) -> Point:
    return Point(x=p.x + dx, y=p.y + dy)


def translate_floorplan(fp: NormalizedFloorplan, dx: float, dy: float) -> NormalizedFloorplan:
    """A copy of the plan moved by (dx, dy) metres."""
    out = fp.model_copy(deep=True)
    if not dx and not dy:
        return out
    for wall in out.walls:
        wall.start, wall.end = _move(wall.start, dx, dy), _move(wall.end, dx, dy)
    for room in out.rooms:
        room.polygon = [_move(p, dx, dy) for p in room.polygon]
    for opening in out.openings:
        opening.start, opening.end = _move(opening.start, dx, dy), _move(opening.end, dx, dy)
    for stair in out.stairs:
        stair.polygon = [_move(p, dx, dy) for p in stair.polygon]
    for fixture in out.fixtures:
        fixture.center = _move(fixture.center, dx, dy)
    minx, miny, maxx, maxy = out.bounds
    out.bounds = (minx + dx, miny + dy, maxx + dx, maxy + dy)
    return out


# --- outlines and alignment ----------------------------------------------------
def outline(fp: NormalizedFloorplan):
    """The building's footprint on this plan: rooms and walls, holes filled."""
    parts = []
    for room in fp.rooms:
        if len(room.polygon) >= 3:
            poly = Polygon([(p.x, p.y) for p in room.polygon])
            parts.append(poly if poly.is_valid else poly.buffer(0))
    for wall in fp.walls:
        line = LineString([(wall.start.x, wall.start.y), (wall.end.x, wall.end.y)])
        if line.length > 0:
            parts.append(line.buffer((wall.thickness_m or 0.15) / 2, cap_style=2))
    if not parts:
        return None
    shape = unary_union(parts).buffer(0.3).buffer(-0.3)
    polys = list(getattr(shape, "geoms", [shape]))
    return unary_union([Polygon(p.exterior) for p in polys if isinstance(p, Polygon)])


def _iou(a, b) -> float:
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    union = a.union(b).area
    return a.intersection(b).area / union if union > 0 else 0.0


def _shifted(poly, dx: float, dy: float):
    from shapely.affinity import translate

    return translate(poly, dx, dy)


def align_offset(lower: NormalizedFloorplan, upper: NormalizedFloorplan) -> tuple[float, float, str]:
    """(dx, dy, how) that moves `upper` over `lower`.

    Candidates: every stair-over-stair match, and the outlines' bounding boxes
    lined up by corners and centres; each is scored by how much the two
    footprints overlap. A stair match wins unless an outline match overlaps
    clearly more (stairs are the one thing two floors must share).
    """
    a, b = outline(lower), outline(upper)
    if a is None or b is None:
        return 0.0, 0.0, "no outline"
    ax0, ay0, ax1, ay1 = a.bounds
    bx0, by0, bx1, by1 = b.bounds
    xs = {ax0 - bx0, ax1 - bx1, (ax0 + ax1) / 2 - (bx0 + bx1) / 2}
    ys = {ay0 - by0, ay1 - by1, (ay0 + ay1) / 2 - (by0 + by1) / 2}
    outline_best = max(((dx, dy, _iou(a, _shifted(b, dx, dy))) for dx in xs for dy in ys),
                       key=lambda c: c[2])

    def centre(stair):
        return Polygon([(p.x, p.y) for p in stair.polygon]).centroid

    stair_best = None
    for sa in lower.stairs:
        for sb in upper.stairs:
            ca, cb = centre(sa), centre(sb)
            dx, dy = ca.x - cb.x, ca.y - cb.y
            score = _iou(a, _shifted(b, dx, dy))
            if stair_best is None or score > stair_best[2]:
                stair_best = (dx, dy, score)

    if stair_best and stair_best[2] + STAIR_PREFERENCE >= outline_best[2]:
        dx, dy, score = stair_best
        return round(dx, 3), round(dy, 3), f"stairs over stairs (footprints overlap {score:.0%})"
    dx, dy, score = outline_best
    return round(dx, 3), round(dy, 3), f"outlines lined up (overlap {score:.0%})"


def scale_mismatch(lower: NormalizedFloorplan, upper: NormalizedFloorplan) -> float | None:
    """Ratio of footprint areas when two floors look drawn at different scales."""
    a, b = outline(lower), outline(upper)
    if a is None or b is None or a.area <= 0 or b.area <= 0:
        return None
    ratio = b.area / a.area
    return ratio if ratio > 1.6 or ratio < 1 / 1.6 else None


# --- several floors on one sheet -----------------------------------------------
def floor_clusters(fp: NormalizedFloorplan) -> list:
    """Separate drawings on one sheet: footprints that do not touch, big
    enough to be a floor. Ordered as read: left to right when they sit side by
    side, otherwise top to bottom."""
    shape = outline(fp)
    if shape is None:
        return []
    blobs = list(getattr(shape.buffer(CLUSTER_GAP_M / 2), "geoms", [shape.buffer(CLUSTER_GAP_M / 2)]))
    floors = []
    for blob in blobs:
        rooms = [r for r in fp.rooms if len(r.polygon) >= 3
                 and blob.contains(Polygon([(p.x, p.y) for p in r.polygon]).representative_point())]
        if blob.area >= MIN_FLOOR_AREA_M2 and len(rooms) >= MIN_FLOOR_ROOMS:
            floors.append(blob)
    if len(floors) < 2:
        return floors
    side_by_side = all(
        f.bounds[2] <= g.bounds[0] + 1e-6 or g.bounds[2] <= f.bounds[0] + 1e-6
        for i, f in enumerate(floors) for g in floors[i + 1:])
    if side_by_side:
        return sorted(floors, key=lambda f: f.bounds[0])
    return sorted(floors, key=lambda f: -f.bounds[3])


def split_floorplan(fp: NormalizedFloorplan) -> list[NormalizedFloorplan]:
    """One plan per separate drawing on the sheet (see `floor_clusters`).

    Every element goes to the cluster that holds its middle. Room ids are
    kept; wall indices of openings are renumbered.
    """
    clusters = floor_clusters(fp)
    if len(clusters) < 2:
        return [fp.model_copy(deep=True)]
    out = []
    for blob in clusters:
        def inside(x: float, y: float) -> bool:
            return blob.contains(SPoint(x, y))

        part = fp.model_copy(deep=True)
        keep = [i for i, w in enumerate(fp.walls)
                if inside((w.start.x + w.end.x) / 2, (w.start.y + w.end.y) / 2)]
        renumber = {old: new for new, old in enumerate(keep)}
        part.walls = [part.walls[i] for i in keep]
        part.rooms = [r for r in part.rooms if len(r.polygon) >= 3 and blob.contains(
            Polygon([(p.x, p.y) for p in r.polygon]).representative_point())]
        part.openings = [o for o in part.openings
                         if inside((o.start.x + o.end.x) / 2, (o.start.y + o.end.y) / 2)]
        for o in part.openings:
            o.wall_index = renumber.get(o.wall_index) if o.wall_index is not None else None
        part.stairs = [s for s in part.stairs if blob.contains(
            Polygon([(p.x, p.y) for p in s.polygon]).centroid)]
        part.fixtures = [f for f in part.fixtures if inside(f.center.x, f.center.y)]
        room_ids = {r.id for r in part.rooms}
        part.exits = [e for e in part.exits if e in room_ids]
        part.assumptions = [a for a in part.assumptions
                            if not a.target.startswith("room_") or a.target in room_ids]
        x0, y0, x1, y1 = blob.bounds
        part.bounds = (x0, y0, x1, y1)
        part.warnings = [w for w in fp.warnings if not w.startswith("Several floors")]
        out.append(part)
    return out


def several_floors_note(fp: NormalizedFloorplan) -> str | None:
    """A warning for uploads that look like several floors on one sheet."""
    count = len(floor_clusters(fp))
    if count < 2:
        return None
    return (f"Several floors on one sheet: {count} separate plans were found. "
            "Split them into a building (one level each) to stack them in 3D.")
