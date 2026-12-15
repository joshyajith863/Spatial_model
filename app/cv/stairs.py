"""Stairs in raster plans: a run of short, evenly spaced parallel treads.

A stair is drawn as treads: straight lines of the same length (the stair
width, ~0.55-1.8 m), stacked at an even tread depth (~0.15-0.45 m), at least
four of them. That rules out what merely looks similar:

    terrace paving / canopy slats   lines far wider than any stair
    floor tiling                     tread lines crossed by an equally spaced
                                     perpendicular grid
    brickwork (chimney, fireplace)   courses crossed by staggered joints
    dimension / hatch lines          not a stack of equal, evenly spaced lines

detect_stairs() works in canonical pixels on the binarised ink, like the rest
of app.cv.raster, and returns axis-aligned boxes.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_TREADS = 4
# Three equal, evenly spaced lines are too common to call a stair: a box with
# a centre line (grills, cabinets) and windows drawn across a wall look the
# same. Short flights of 3 treads are therefore not reported.
STAIR_WIDTH_M = (0.55, 1.8)
TREAD_DEPTH_M = (0.15, 0.45)
SPACING_TOLERANCE = 0.3     # every gap within +-30% of the median gap
MIN_OVERLAP = 0.7           # treads share most of their span


@dataclass
class StairBox:
    x0: float
    y0: float
    x1: float
    y1: float
    treads: int
    tread_px: float           # median tread depth in px
    horizontal: bool          # treads run along x (stair climbs along y)


def detect_stairs(ink: np.ndarray, ppm: float) -> list[StairBox]:
    """Stair boxes in `ink`'s pixel frame. `ppm` = pixels per metre there."""
    if ppm <= 0 or not ink.any():
        return []
    # The raw ink, walls included: on coarse scans treads are as thick as thin
    # walls and end up in the wall mask, and a stair's sides often are walls.
    # Thick wall runs drop out anyway (too thick to be a tread line).
    lines = (ink > 0).astype(np.uint8)
    found = [_boxes(lines, ppm, horizontal=True)]
    found.append([StairBox(b.y0, b.x0, b.y1, b.x1, b.treads, b.tread_px, False)
                  for b in _boxes(lines.T.copy(), ppm, horizontal=True)])
    return _drop_overlaps([b for group in found for b in group])


def _boxes(lines: np.ndarray, ppm: float, horizontal: bool) -> list[StairBox]:
    """Stairs whose treads are horizontal lines of `lines`."""
    min_w, max_w = STAIR_WIDTH_M[0] * ppm, STAIR_WIDTH_M[1] * ppm
    min_d, max_d = TREAD_DEPTH_M[0] * ppm, TREAD_DEPTH_M[1] * ppm
    if min_d < 3:
        return []  # too coarse to resolve treads
    kernel = max(5, int(round(0.8 * min_w)))
    runs = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((1, kernel), np.uint8))
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    max_thick = max(5, int(round(0.08 * ppm)) + 2)  # scans blur thin lines

    treads = []  # (y_centre, x0, x1)
    for label in range(1, n):
        x, y, w, h, _area = (int(v) for v in stats[label])
        if h > max_thick:
            continue
        # Anything wider than a stair is paving/slats/dimension lines: keep it
        # out entirely rather than as a candidate tread.
        if w < min_w or w > max_w:
            continue
        treads.append((y + h / 2.0, float(x), float(x + w)))
    treads.sort()

    used = [False] * len(treads)
    out: list[StairBox] = []
    for i in range(len(treads)):
        if used[i]:
            continue
        chain = [i]
        while True:
            yc, x0, x1 = treads[chain[-1]]
            nxt = None
            for j in range(chain[-1] + 1, len(treads)):
                yj, a, b = treads[j]
                if yj - yc > max_d:
                    break
                if used[j] or yj - yc < min_d:
                    continue
                overlap = min(x1, b) - max(x0, a)
                if overlap >= MIN_OVERLAP * min(x1 - x0, b - a):
                    nxt = j
                    break
            if nxt is None:
                break
            chain.append(nxt)
        if len(chain) < MIN_TREADS:
            continue
        ys = np.array([treads[k][0] for k in chain])
        gaps = np.diff(ys)
        depth = float(np.median(gaps))
        if np.any(np.abs(gaps - depth) > SPACING_TOLERANCE * depth):
            continue
        x0 = float(np.median([treads[k][1] for k in chain]))
        x1 = float(np.median([treads[k][2] for k in chain]))
        y0, y1 = float(ys[0]), float(ys[-1])
        if _is_grid(lines, x0, y0, x1, y1, depth) or _is_masonry(lines, ys, x0, x1):
            continue
        for k in chain:
            used[k] = True
        out.append(StairBox(x0, y0, x1, y1, len(chain), depth, horizontal))
    return out


def _is_grid(lines: np.ndarray, x0: float, y0: float, x1: float, y1: float,
             depth: float) -> bool:
    """Tiling: perpendicular lines cross the run at about the tread spacing
    (tiles are square). A stair has at most a centre/walking line inside."""
    ya, yb = int(round(y0)), int(round(y1))
    margin = max(2, int(round(0.12 * (x1 - x0))))   # the stair's own sides
    xa, xb = int(round(x0)) + margin, int(round(x1)) - margin
    if yb - ya < 4 or xb - xa < 4:
        return False
    patch = lines[ya:yb + 1, xa:xb]
    # Judge columns only on the rows between treads (thick treads would
    # otherwise make every column look inked).
    between = patch.mean(axis=1) < 0.5
    if between.sum() < 2:
        return False
    columns = patch[between].mean(axis=0) >= 0.7
    starts = np.flatnonzero(np.diff(np.concatenate([[0], columns.astype(int)])) == 1)
    if starts.size < 2:
        return False
    spacing = float(np.median(np.diff(starts)))
    if starts.size == 2:  # could be a walking line next to a side wall
        return 0.75 * depth <= spacing <= 1.33 * depth
    return 0.6 * depth <= spacing <= 1.6 * depth


def _is_masonry(lines: np.ndarray, ys: np.ndarray, x0: float, x1: float) -> bool:
    """Brickwork (chimneys, fireplaces): every course is crossed by short
    joints, staggered from course to course. Between stair treads there is
    nothing, or one walking line at the same place in every gap."""
    margin = max(2, int(round(0.12 * (x1 - x0))))
    xa, xb = int(round(x0)) + margin, int(round(x1)) - margin
    if xb - xa < 4:
        return False
    joint_sets = []
    for top, bottom in zip(ys[:-1], ys[1:]):
        # The band between two treads, clear of the tread lines themselves.
        ya, yb = int(round(top)) + 2, int(round(bottom)) - 2
        if yb - ya < 2:
            continue
        band = lines[ya:yb + 1, xa:xb]
        joint_sets.append(set(np.flatnonzero(band.mean(axis=0) >= 0.6).tolist()))
    gaps = len(ys) - 1
    with_joint = [j for j in joint_sets if j]
    if len(with_joint) < max(2, int(np.ceil(0.6 * gaps))):
        return False
    # A walking line is the same column in every gap; brick joints move.
    common = set.intersection(*with_joint)
    return any(len(j - common) > 0 for j in with_joint)


def _drop_overlaps(boxes: list[StairBox]) -> list[StairBox]:
    boxes = sorted(boxes, key=lambda b: -b.treads)
    kept: list[StairBox] = []
    for b in boxes:
        if any(min(b.x1, k.x1) > max(b.x0, k.x0) and min(b.y1, k.y1) > max(b.y0, k.y0)
               for k in kept):
            continue
        kept.append(b)
    return kept


def stairs_to_plan(boxes: list[StairBox], to_plan, px_per_m: float, rooms=()) -> list:
    """StairBox (pixel frame of `to_plan`) -> app.models.Stair, each placed in
    the room that contains its centre, if any."""
    from shapely.geometry import Point as ShapelyPoint, Polygon

    from app.models import Point, Stair

    shapes = []
    for room in rooms:
        try:
            shapes.append((room.id, Polygon([(p.x, p.y) for p in room.polygon])))
        except Exception:  # degenerate ring
            continue
    out = []
    for b in boxes:
        corners = [to_plan(b.x0, b.y0), to_plan(b.x1, b.y0), to_plan(b.x1, b.y1), to_plan(b.x0, b.y1)]
        cx = sum(c[0] for c in corners) / 4.0
        cy = sum(c[1] for c in corners) / 4.0
        room_id = next((rid for rid, poly in shapes
                        if poly.is_valid and poly.contains(ShapelyPoint(cx, cy))), None)
        across = (b.x1 - b.x0) if b.horizontal else (b.y1 - b.y0)
        out.append(Stair(
            polygon=[Point(x=x, y=y) for x, y in corners],
            treads=b.treads,
            tread_depth_m=round(b.tread_px / px_per_m, 3),
            width_m=round(across / px_per_m, 3),
            room_id=room_id,
            confidence=0.7,
        ))
    return out
