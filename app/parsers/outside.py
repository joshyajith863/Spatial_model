"""Drop structure that lies outside the rooms (terraces, canopies, site lines).

Raster plans draw more than the building: terrace paving and its edge, canopy
beams, fences, dimension and site lines. Parsers read some of these as walls,
and the door/window step then finds "openings" out on the terrace.

A real wall bounds a room on at least one side (an exterior wall on its inner
side). A real door or window sits on a room's edge. Anything else is outside
structure and is removed. Needs rooms to judge by, so with fewer than
MIN_ROOMS rooms nothing is touched.
"""
from __future__ import annotations

import math

from shapely.geometry import Point as ShapelyPoint, Polygon
from shapely.ops import unary_union

from app.models import NormalizedFloorplan

MIN_ROOMS = 2
SIDE_PROBE_M = 0.3        # how far beyond the wall face to look for a room
MIN_ROOM_SIDE_SHARE = 0.25  # share of a wall's length that must face a room
OPENING_REACH_M = 0.6     # opening midpoint must be this close to a room


def drop_outside_structure(fp: NormalizedFloorplan) -> tuple[int, int, int]:
    """Remove walls and openings outside the rooms, in place.

    Walls are trimmed to the stretches that face a room (stretches over
    MAX_BRIDGE_M that face none are cut out); walls with nothing left are
    dropped. Returns (walls_dropped, walls_trimmed, openings_dropped). Opening wall_index
    values are remapped to the kept wall pieces.
    """
    shapes = []
    for room in fp.rooms:
        poly = Polygon([(p.x, p.y) for p in room.polygon])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            shapes.append(poly)
    if len(shapes) < MIN_ROOMS:
        return 0, 0, 0
    rooms = unary_union(shapes)

    # Each wall keeps only the stretches that face a room. A wall can be real
    # inside the house and carry on across a terrace as the terrace edge.
    pieces_of: list[list[int]] = []
    walls = []
    for wall in fp.walls:
        ids = []
        for start, end in _room_facing_stretches(wall, rooms):
            ids.append(len(walls))
            walls.append(wall.model_copy(update={
                "start": wall.start.model_copy(update={"x": start[0], "y": start[1]}),
                "end": wall.end.model_copy(update={"x": end[0], "y": end[1]}),
            }))
        pieces_of.append(ids)

    openings = []
    for opening in fp.openings:
        mid = ShapelyPoint((opening.start.x + opening.end.x) / 2.0,
                           (opening.start.y + opening.end.y) / 2.0)
        thickness = 0.0
        if opening.wall_index is not None and opening.wall_index < len(fp.walls):
            thickness = fp.walls[opening.wall_index].thickness_m or 0.0
        if rooms.distance(mid) > max(OPENING_REACH_M, thickness + SIDE_PROBE_M):
            continue
        if opening.wall_index is not None and opening.wall_index < len(pieces_of):
            opening.wall_index = _nearest_piece(walls, pieces_of[opening.wall_index], mid)
        openings.append(opening)

    original = {id(w): (w.start.x, w.start.y, w.end.x, w.end.y) for w in fp.walls}
    trimmed = 0
    for wall, ids in zip(fp.walls, pieces_of):
        if ids and (len(ids) > 1 or (walls[ids[0]].start.x, walls[ids[0]].start.y,
                                     walls[ids[0]].end.x, walls[ids[0]].end.y) != original[id(wall)]):
            trimmed += 1
    dropped = (sum(1 for ids in pieces_of if not ids), trimmed, len(fp.openings) - len(openings))
    fp.walls = walls
    fp.openings = openings
    return dropped


STEP_M = 0.2             # sampling step along a wall
MAX_BRIDGE_M = 1.0       # non-facing stretches shorter than this are kept
                         # (doorways, corners, a room that stops short)


def _room_facing_stretches(wall, rooms) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """(start, end) of the parts of `wall` that have a room on either side."""
    ax, ay, bx, by = wall.start.x, wall.start.y, wall.end.x, wall.end.y
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-9:
        near = rooms.distance(ShapelyPoint(ax, ay)) <= SIDE_PROBE_M
        return [((ax, ay), (bx, by))] if near else []
    ux, uy = (bx - ax) / length, (by - ay) / length
    nx, ny = -uy, ux
    reach = (wall.thickness_m or 0.15) / 2.0 + SIDE_PROBE_M
    count = max(3, int(math.ceil(length / STEP_M)))
    ts = [(k + 0.5) / count for k in range(count)]
    facing = []
    for t in ts:
        px, py = ax + (bx - ax) * t, ay + (by - ay) * t
        facing.append(any(
            rooms.distance(ShapelyPoint(px + sign * nx * reach, py + sign * ny * reach)) <= 0.05
            for sign in (1.0, -1.0)
        ))
    if not any(facing):
        return []
    if all(facing):
        return [((ax, ay), (bx, by))]

    # Close short non-facing runs, then keep the facing runs.
    bridge = max(1, int(round(MAX_BRIDGE_M / (length / count))))
    filled = facing[:]
    k = 0
    while k < count:
        if filled[k]:
            k += 1
            continue
        j = k
        while j < count and not filled[j]:
            j += 1
        # Short runs stay, at the wall's ends too: a wall's last few cm at a
        # corner run along the perpendicular wall and face no room.
        if j - k <= bridge:
            for m in range(k, j):
                filled[m] = True
        k = j
    stretches = []
    k = 0
    while k < count:
        if not filled[k]:
            k += 1
            continue
        j = k
        while j < count and filled[j]:
            j += 1
        # Runs that reach a wall end keep that end exactly.
        t0 = 0.0 if k == 0 else k / count
        t1 = 1.0 if j == count else j / count
        if (t1 - t0) * length >= STEP_M:
            stretches.append(((ax + (bx - ax) * t0, ay + (by - ay) * t0),
                              (ax + (bx - ax) * t1, ay + (by - ay) * t1)))
        k = j
    return stretches


def _nearest_piece(walls, ids: list[int], mid: ShapelyPoint) -> int | None:
    from shapely.geometry import LineString

    best, best_d = None, math.inf
    for i in ids:
        w = walls[i]
        d = LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).distance(mid)
        if d < best_d:
            best, best_d = i, d
    return best
