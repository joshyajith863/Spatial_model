"""Built-in wardrobes read from a raster plan.

Plans draw a wardrobe (and other tall built-in cabinets) as a strip about
0.6 m deep standing against a wall, split by thin lines into a row of empty,
rectangular cells, often with a dashed hanging rail along it. That is what
is looked for:

* cells: enclosed regions of paper (walls and lines are the boundaries),
  rectangular (they fill most of their bounding box: a sink, a stove or a
  toilet drawn inside a counter cuts it up, so counters fall out), 0.25 to
  1.3 m across, 0.35 to 0.9 m deep;
* strips: cells side by side with the same depth, sharing a divider line;
  two or more cells, or one long cell (MIN_SINGLE_M) with a hanging rail;
* against a wall along a long side, inside the building, off any stair.

Beds (one big box with a diagonal) are too deep, sauna benches and stair
treads too shallow, so neither is taken. Each strip becomes a Cabinet; the
3D model stands it up as a full-height block.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.models import Cabinet, NormalizedFloorplan, Point

INK_LIGHT = 200            # darker than this is a drawn line (room fill is lighter)
CELL_SIDE_M = (0.25, 1.3)  # a cabinet unit, across
CELL_DEPTH_M = (0.35, 0.9)
CELL_FILL = 0.85           # share of its bounding box a clean cell covers
RAIL_CELL_MAX_M = 2.6      # one long cell with a rail drawn in it, at most
MIN_STRIP_M = 0.8
MIN_SINGLE_M = 1.2         # a lone cell (with a rail) must be a proper wardrobe length
WALL_TOUCH_M = 0.25        # long side this close to a wall...
WALL_TOUCH_FRAC = 0.6      # ...along this much of its length
DEFAULT_HEIGHT_M = 2.1


def _walls_mask(fp: NormalizedFloorplan, ppm: float, h: int, shape) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for wall in fp.walls:
        t = max(2, int(round((wall.thickness_m or 0.2) * ppm)))
        a = (int(round(wall.start.x * ppm)), int(round(h - wall.start.y * ppm)))
        b = (int(round(wall.end.x * ppm)), int(round(h - wall.end.y * ppm)))
        cv2.line(mask, a, b, 255, t)
    return mask


def _has_rail(cell: np.ndarray, horizontal: bool) -> bool:
    """A dashed line along the middle of the cell (the hanging rail)."""
    holes = cell == 0
    if horizontal:
        band = holes[holes.shape[0] // 3: 2 * holes.shape[0] // 3, :]
        along = band.any(axis=0)
    else:
        band = holes[:, holes.shape[1] // 3: 2 * holes.shape[1] // 3]
        along = band.any(axis=1)
    inner = along[len(along) // 10: len(along) - len(along) // 10]
    return inner.size > 0 and 0.25 <= inner.mean() <= 0.9


def detect_cabinets(rgb: np.ndarray, fp: NormalizedFloorplan, ppm: float) -> list[Cabinet]:
    """Wardrobe strips in a raster plan; fp holds the final walls (metres, y up,
    image height = the raster's)."""
    if ppm <= 0 or not fp.walls:
        return []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h, w = gray.shape
    walls = _walls_mask(fp, ppm, h, gray.shape)
    barrier = ((gray < INK_LIGHT).astype(np.uint8) * 255) | walls
    paper = (barrier == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)

    lo, hi = CELL_SIDE_M[0] * ppm, RAIL_CELL_MAX_M * ppm
    cells = []   # (x, y, bw, bh, rail)
    for k in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[k])
        short, long_ = min(bw, bh), max(bw, bh)
        if not (CELL_DEPTH_M[0] * ppm <= short <= CELL_DEPTH_M[1] * ppm) or long_ > hi or long_ < lo:
            continue
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue  # the paper around the drawing
        sub = (labels[y:y + bh, x:x + bw] == k)
        # Fill of the cell, a dashed rail inside it allowed.
        rail = _has_rail(sub.astype(np.uint8), horizontal=bw >= bh)
        if area < CELL_FILL * bw * bh and not (rail and area >= 0.75 * bw * bh):
            continue
        if long_ > CELL_SIDE_M[1] * ppm and not rail:
            continue  # a long empty strip: a corridor or a gap, not a cabinet
        cells.append((x, y, bw, bh, rail))

    # Chain cells that share a divider line and have the same depth.
    parent = list(range(len(cells)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    gap = max(3, int(0.06 * ppm))
    for i, (xi, yi, wi, hi_, _) in enumerate(cells):
        for j in range(i + 1, len(cells)):
            xj, yj, wj, hj, _ = cells[j]
            # side by side horizontally: same rows, touching columns
            same_rows = abs(yi - yj) <= gap and abs(hi_ - hj) <= max(gap, 0.2 * min(hi_, hj))
            touch_x = -gap <= xj - (xi + wi) <= gap or -gap <= xi - (xj + wj) <= gap
            same_cols = abs(xi - xj) <= gap and abs(wi - wj) <= max(gap, 0.2 * min(wi, wj))
            touch_y = -gap <= yj - (yi + hi_) <= gap or -gap <= yi - (yj + hj) <= gap
            if (same_rows and touch_x and hi_ <= CELL_DEPTH_M[1] * ppm) or \
               (same_cols and touch_y and wi <= CELL_DEPTH_M[1] * ppm):
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(len(cells)):
        groups.setdefault(find(i), []).append(i)

    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    wall_geom = unary_union([
        LineString([(wl.start.x, wl.start.y), (wl.end.x, wl.end.y)]).buffer(
            (wl.thickness_m or 0.2) / 2, cap_style=2)
        for wl in fp.walls if (wl.start.x, wl.start.y) != (wl.end.x, wl.end.y)])
    rooms = unary_union([Polygon([(p.x, p.y) for p in r.polygon]).buffer(0)
                         for r in fp.rooms if len(r.polygon) >= 3]) if fp.rooms else None
    stairs = unary_union([Polygon([(p.x, p.y) for p in s.polygon]).buffer(0.1)
                          for s in fp.stairs if len(s.polygon) >= 3]) if fp.stairs else None

    to_plan = lambda x, y: (x / ppm, (h - y) / ppm)
    found: list[Cabinet] = []
    for members in groups.values():
        rail = any(cells[i][4] for i in members)
        if len(members) < 2 and not rail:
            continue
        x0 = min(cells[i][0] for i in members)
        y0 = min(cells[i][1] for i in members)
        x1 = max(cells[i][0] + cells[i][2] for i in members)
        y1 = max(cells[i][1] + cells[i][3] for i in members)
        # Out to the lines around the cells (half a line each side).
        pad = 1
        (ax, ay), (bx, by) = to_plan(x0 - pad, y1 + pad), to_plan(x1 + pad, y0 - pad)
        width, depth = sorted([bx - ax, by - ay], reverse=True)
        if len(members) == 1 and width < MIN_SINGLE_M:
            continue
        if width < MIN_STRIP_M or not (CELL_DEPTH_M[0] <= depth <= CELL_DEPTH_M[1] + 0.05):
            continue
        rect = Polygon([(ax, ay), (bx, ay), (bx, by), (ax, by)])
        if rooms is not None and not rooms.buffer(0.3).contains(rect.centroid):
            continue
        if stairs is not None and stairs.intersects(rect):
            continue
        # Standing against a wall along a long side.
        if bx - ax >= by - ay:
            sides = [((ax, ay), (bx, ay)), ((ax, by), (bx, by))]
        else:
            sides = [((ax, ay), (ax, by)), ((bx, ay), (bx, by))]
        against = False
        for p, q in sides:
            pts = [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in np.linspace(0.05, 0.95, 10)]
            near = sum(1 for pt in pts if wall_geom.distance(_pt(pt)) <= WALL_TOUCH_M)
            if near >= WALL_TOUCH_FRAC * len(pts):
                against = True
        if not against:
            continue
        room_id = None
        for room in fp.rooms:
            if len(room.polygon) >= 3 and Polygon([(p.x, p.y) for p in room.polygon]).buffer(0.3).contains(rect.centroid):
                room_id = room.id
                break
        found.append(Cabinet(
            polygon=[Point(x=round(x, 3), y=round(y, 3)) for x, y in ((ax, ay), (bx, ay), (bx, by), (ax, by))],
            width_m=round(width, 2), depth_m=round(depth, 2), height_m=DEFAULT_HEIGHT_M,
            units=len(members), room_id=room_id,
            confidence=round(min(0.8, 0.45 + 0.1 * len(members) + (0.1 if rail else 0.0)), 2),
        ))
    return found


def _pt(p):
    from shapely.geometry import Point as _P
    return _P(p)
