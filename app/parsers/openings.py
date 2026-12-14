"""Wall-gap geometry shared by the DXF and raster parsers.

A door or window shows up in wall linework as a *gap*: two wall ends that point
at each other along the same line, a door/window width apart. Finding those
pairs is format-independent, so both parsers use this module:

    find_wall_gaps(segments)        -> centred gap segments (start, end, width)
    nearest_wall_index(walls, a, b) -> which wall an opening belongs to

Double-line walls (CAD faces) produce one gap per face; those are merged into a
single gap on the wall centre line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Segment = tuple[tuple[float, float], tuple[float, float]]

# Wall ends must point at each other within ~10 degrees.
FACING_COS = math.cos(math.radians(10.0))


@dataclass
class Gap:
    start: tuple[float, float]
    end: tuple[float, float]
    width: float
    faces: int = 1  # how many parallel wall faces showed this gap

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.start[0] + self.end[0]) / 2.0, (self.start[1] + self.end[1]) / 2.0)

    @property
    def direction(self) -> tuple[float, float]:
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        length = math.hypot(dx, dy) or 1.0
        return dx / length, dy / length


def find_wall_gaps(
    segments: list[Segment],
    min_gap: float,
    max_gap: float,
    merge_distance: float | None = None,
    max_offset: float | None = None,
) -> list[Gap]:
    """Gaps between collinear wall ends that face each other.

    Each wall end keeps only its nearest facing partner, and a pair is kept only
    when that choice is mutual, so a run `a | gap | b | gap | c` yields the two
    real gaps and not the long a-c one. Gaps found on parallel faces of the same
    wall (within `merge_distance`, default `max(min_gap, 0.5)`) are averaged.

    `max_offset` caps how far sideways the two ends may sit from each other's
    centre line. The angle tolerance alone lets a long gap drift a lot (10
    degrees over 2 m is 0.35 m), which pairs ends of unrelated parallel walls.
    """
    ends, dirs, owner = [], [], []
    for index, (a, b) in enumerate(segments):
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        length = math.hypot(bx - ax, by - ay)
        if length < 1e-9:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        ends += [(ax, ay), (bx, by)]
        dirs += [(-ux, -uy), (ux, uy)]  # outward from the segment at each end
        owner += [index, index]
    if len(ends) < 2:
        return []

    points = np.asarray(ends, dtype=float)
    outward = np.asarray(dirs, dtype=float)
    owners = np.asarray(owner)
    count = len(points)
    best_partner = np.full(count, -1)
    best_distance = np.full(count, np.inf)

    chunk = 1024  # bounds memory on large plans (count x chunk pair matrix)
    for lo in range(0, count, chunk):
        hi = min(count, lo + chunk)
        delta = points[None, :, :] - points[lo:hi, None, :]          # (c, n, 2)
        distance = np.hypot(delta[..., 0], delta[..., 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            unit = delta / distance[..., None]
        towards = np.einsum("ij,inj->in", outward[lo:hi], unit)       # i points at j
        back = -np.einsum("nj,inj->in", outward, unit)                # j points at i
        # Sideways offset of j from i's centre line.
        lateral = np.abs(outward[lo:hi, None, 0] * delta[..., 1]
                         - outward[lo:hi, None, 1] * delta[..., 0])
        offset_ok = (lateral <= max_offset) if max_offset is not None else True
        valid = (
            offset_ok
            & (distance >= min_gap) & (distance <= max_gap)
            & (towards >= FACING_COS) & (back >= FACING_COS)
            & (owners[None, :] != owners[lo:hi, None])
        )
        masked = np.where(valid, distance, np.inf)
        partner = np.argmin(masked, axis=1)
        nearest = masked[np.arange(hi - lo), partner]
        found = np.isfinite(nearest)
        best_partner[lo:hi][found] = partner[found]
        best_distance[lo:hi][found] = nearest[found]

    raw: list[Gap] = []
    for i in range(count):
        j = int(best_partner[i])
        if j > i and int(best_partner[j]) == i:
            a, b = tuple(points[i]), tuple(points[j])
            raw.append(Gap(start=a, end=b, width=float(best_distance[i])))

    return _merge_parallel(raw, merge_distance if merge_distance is not None
                           else max(min_gap, 0.5))


def _merge_parallel(gaps: list[Gap], merge_distance: float) -> list[Gap]:
    """Average gaps that are the same opening seen on two wall faces."""
    merged: list[Gap] = []
    used = [False] * len(gaps)
    for i, gap in enumerate(gaps):
        if used[i]:
            continue
        group = [gap]
        used[i] = True
        ux, uy = gap.direction
        for j in range(i + 1, len(gaps)):
            other = gaps[j]
            if used[j]:
                continue
            vx, vy = other.direction
            if abs(ux * vx + uy * vy) < FACING_COS:
                continue
            mx, my = gap.midpoint
            ox, oy = other.midpoint
            if math.hypot(mx - ox, my - oy) > merge_distance:
                continue
            if abs(other.width - gap.width) > 0.25 * max(gap.width, other.width):
                continue
            group.append(other)
            used[j] = True
        merged.append(_average(group))
    return merged


def _average(group: list[Gap]) -> Gap:
    if len(group) == 1:
        return group[0]
    ux, uy = group[0].direction
    starts, ends = [], []
    for gap in group:
        a, b = gap.start, gap.end
        # Orient every member the same way before averaging.
        if (b[0] - a[0]) * ux + (b[1] - a[1]) * uy < 0:
            a, b = b, a
        starts.append(a)
        ends.append(b)
    start = (sum(p[0] for p in starts) / len(starts), sum(p[1] for p in starts) / len(starts))
    end = (sum(p[0] for p in ends) / len(ends), sum(p[1] for p in ends) / len(ends))
    return Gap(start=start, end=end, width=math.hypot(end[0] - start[0], end[1] - start[1]),
               faces=len(group))


def point_segment_distance(px: float, py: float, ax: float, ay: float,
                           bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def nearest_wall_index(walls, start, end, max_distance: float) -> int | None:
    """Index of the wall an opening sits on: closest to the opening's ends and
    midpoint, and roughly parallel to it (a perpendicular wall at the jamb is
    close too, but the opening is not cut into that one)."""
    sx, sy = start
    ex, ey = end
    mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0
    length = math.hypot(ex - sx, ey - sy) or 1.0
    ox, oy = (ex - sx) / length, (ey - sy) / length

    best, best_score = None, max_distance
    for index, wall in enumerate(walls):
        ax, ay, bx, by = wall.start.x, wall.start.y, wall.end.x, wall.end.y
        wall_length = math.hypot(bx - ax, by - ay)
        if wall_length < 1e-9:
            continue
        parallel = abs(((bx - ax) * ox + (by - ay) * oy) / wall_length)
        if parallel < 0.9:
            continue
        score = min(
            point_segment_distance(mx, my, ax, ay, bx, by),
            point_segment_distance(sx, sy, ax, ay, bx, by),
            point_segment_distance(ex, ey, ax, ay, bx, by),
        )
        if score <= best_score:
            best, best_score = index, score
    return best
