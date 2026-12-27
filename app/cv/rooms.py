"""Rooms of an image plan: the space between the final walls, with the doorways shut.

The model's floor mask says where there is a room, but not well where it ends: door
swings are missing from it, its edges wobble, and it stops short of the walls. The walls
and openings read from the plan give the edges; the floor mask only says which of the
enclosed spaces are rooms, and stands in where a wall was missed and the space is open.

All coordinates are image pixels.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

WORK_SIDE = 1600      # px; large scans are worked out at this size
ROOM_COVER = 0.35     # an enclosed space with this share of model floor is a room
SWING_SPLIT = 0.6     # two pieces parted only by a door symbol are one room
GROUND_WALLED = 0.4   # less of its edge along walls: open ground...
GROUND_SIZE = 0.5     # ...when it is at least this large beside the largest real room
WALLED = 0.75         # a real room has walls along this much of its edge
EDGE_PX = 1.5         # polygon simplification


def _strip(mask: np.ndarray, a, b, thickness: float) -> None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = float(np.hypot(*d))
    if n < 1e-6:
        return
    side = np.array([-d[1], d[0]]) / n * max(thickness - 1.0, 1.0) / 2     # fillPoly also paints the edge
    a, b = a - 0.5, b - 0.5                                                # and works on pixel centres
    cv2.fillPoly(mask, [np.round([a + side, b + side, b - side, a - side]).astype(np.int32)], 255)


def _ring(component: np.ndarray, scale: float) -> np.ndarray | None:
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    ring = cv2.approxPolyDP(max(contours, key=cv2.contourArea), EDGE_PX, closed=True).reshape(-1, 2)
    if len(ring) < 3:
        return None
    # Contours run through pixel centres: half a pixel out is the real edge.
    grown = Polygon(ring).buffer(0).buffer(0.5, join_style=2)
    grown = max(getattr(grown, "geoms", [grown]), key=lambda g: g.area)
    if grown.is_empty:
        return None
    return (np.asarray(grown.exterior.coords)[:-1] / scale).astype(np.float32)


def rooms_between(walls, closers, floor: np.ndarray, swings: np.ndarray, seeds: np.ndarray,
                  min_area_px: float) -> list[np.ndarray]:
    """Room outlines. `walls` and `closers` (doors, windows) are (start, end, thickness).
    Masks: `floor` as the model saw it, `swings` its door symbols, and `seeds` the floor
    with the walls and doors taken out: one blob for each room the model tells apart."""
    h, w = floor.shape
    s = min(1.0, WORK_SIDE / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    floor, swings, seeds = (cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0 for m in (floor, swings, seeds))
    barrier = np.zeros(size[::-1], np.uint8)
    for a, b, t in [*walls, *closers]:
        _strip(barrier, np.asarray(a) * s, np.asarray(b) * s, t * s)
    least = min_area_px * s * s
    free = barrier == 0

    n, blobs, stats, _ = cv2.connectedComponentsWithStats((seeds & free).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < least)
    blobs[np.isin(blobs, small)] = 0

    out = []
    count, spaces, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    covered = np.bincount(spaces.ravel(), weights=(floor | swings).ravel(), minlength=count)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < least:
            continue
        box = (slice(y, y + bh), slice(x, x + bw))
        here = spaces[box] == i
        if x == 0 or y == 0 or x + bw >= size[0] or y + bh >= size[1] or covered[i] < ROOM_COVER * area:
            here = _seen_floor(here, floor[box], swings[box])     # open to the outside, or mostly not floor
        for part in _parts(here, blobs[box], swings[box]):
            if part.sum() < least:
                continue
            if x + np.flatnonzero(part.any(0))[0] == 0 or y + np.flatnonzero(part.any(1))[0] == 0 \
                    or x + np.flatnonzero(part.any(0))[-1] >= size[0] - 1 or y + np.flatnonzero(part.any(1))[-1] >= size[1] - 1:
                continue
            ring = _ring(part.astype(np.uint8), 1.0)
            if ring is not None:
                out.append(((ring + (x + 0.5, y + 0.5)) / s).astype(np.float32))
    return out


def open_ground(rings, walls, closers) -> list[int]:
    """Which outlines are empty ground beside the house, not rooms: large, with walls along
    only a small part of their edge. (A small one may be a carport or a terrace.)"""
    solid = unary_union([LineString([a, b]).buffer(t / 2 + max(2.0, 0.5 * t)) for a, b, t in [*walls, *closers]
                         if math.dist(a, b) > 1e-6])
    shapes = [Polygon(r).buffer(0) for r in rings]
    walled = [s.exterior.intersection(solid).length / s.exterior.length if s.geom_type == "Polygon" and s.length else 1.0
              for s in shapes]
    house = max((s.area for s, share in zip(shapes, walled) if share >= WALLED), default=0.0)
    return [i for i, (s, share) in enumerate(zip(shapes, walled)) if share < GROUND_WALLED and s.area >= GROUND_SIZE * house > 0]


def _seen_floor(space: np.ndarray, floor: np.ndarray, swings: np.ndarray) -> np.ndarray:
    """The floor the model saw in a space, with the door swings that belong to it
    (not the half of a swing that lies on the other side of a wall)."""
    count, blobs = cv2.connectedComponents((space & (floor | swings)).astype(np.uint8), connectivity=4)
    size = np.bincount(blobs.ravel(), minlength=count)
    seen = np.bincount(blobs.ravel(), weights=floor.ravel(), minlength=count)
    good = seen >= 0.5 * size
    good[0] = False
    return good[blobs]


def _parts(space: np.ndarray, blobs: np.ndarray, swings: np.ndarray) -> list[np.ndarray]:
    """Divide one space among the rooms the model saw in it."""
    ids = [int(i) for i in np.unique(blobs[space]) if i > 0]
    if len(ids) < 2:
        return [space]
    marks = np.ones(space.shape, np.int32)          # 1: not in this space
    marks[space] = 0
    for k, i in enumerate(ids, 2):
        marks[space & (blobs == i)] = k
    marks = cv2.copyMakeBorder(marks, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    flat = np.zeros((*marks.shape, 3), np.uint8)
    marks = cv2.watershed(flat, marks)[1:-1, 1:-1]
    # The lines between two pieces: 3 px bands, so neighbours can be told.
    near = {k: cv2.dilate((marks == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for k in range(2, len(ids) + 2)}
    parent = {k: k for k in near}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    keys = list(near)
    for n, a in enumerate(keys):
        for b in keys[n + 1:]:
            line = near[a] & near[b]
            if line.any() and swings[line].mean() > SWING_SPLIT:
                parent[root(b)] = root(a)           # only a door symbol lies between them
    parts = {}
    for k in keys:
        parts.setdefault(root(k), np.zeros(space.shape, bool))
        parts[root(k)] |= near[k] & space & ((marks == k) | (marks == -1))
    return list(parts.values())
