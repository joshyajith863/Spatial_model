"""Tidy wall corners and openings that cross walls (raster plans).

Two artefacts that read as errors in 2D and 3D:

* Overhanging corners. Log houses draw their corners with the logs crossing
  ("+" instead of "L"), and scans often run a wall a little past the wall it
  meets. A free wall end that runs on past a crossing wall by at most
  OVERHANG_MAX_M is cut back to that wall's outer face, so the two walls
  meet in a clean, filled corner.
* Walls that stop short. A scan or the model can end an inner wall a little
  before the wall it runs into, leaving a slit you can see through in 3D. A
  free end that stops at most GAP_MAX_M short of a crossing wall is extended
  to meet it. Wider gaps are left alone (they are usually doorways whose door
  was not found), and so is any gap with a door or window in it.
* Openings in a row. A porch front is often door, window, door with only a
  sliver of wall between them, and no wall the model found at either end.
  A gap of at most BRIDGE_MAX_M between an opening's end and the next thing
  in line (another opening, a wall running on, or a crossing wall) is filled
  with a wall piece, so the whole row hangs in a wall in 3D instead of being
  dropped as a hole.
* Windows on top of windows. The model can find a long window and shorter
  ones inside it; they are merged into one.
* Openings across a wall. A door read from its swing arc can come out
  perpendicular to its wall (the arc is wider than the gap). An opening that
  crosses a wall at a steep angle is turned to lie along that wall, centred
  where it crossed, so it is cut into the wall instead of sticking out.

Ends that hold an opening (a door jamb) are never trimmed.
"""

from __future__ import annotations

import math

from app.models import NormalizedFloorplan, Point, Wall

OVERHANG_MAX_M = 0.7      # longest corner overhang trimmed
FREE_END_TOL_M = 0.08     # another wall closer than this to an end = joined there
JAMB_TOL_M = 0.25         # an opening end this close to a wall end = a jamb
GAP_MAX_M = 0.6           # longest gap closed: narrower than any doorway
DEFAULT_T = 0.2
BRIDGE_MAX_M = 0.6        # longest gap filled between an opening and what is next in line


def _seg_intersection(p, r, q, s):
    """Intersection of p + t*r and q + u*s; returns (t, u) or None if parallel."""
    cross = r[0] * s[1] - r[1] * s[0]
    if abs(cross) < 1e-9:
        return None
    qp = (q[0] - p[0], q[1] - p[1])
    t = (qp[0] * s[1] - qp[1] * s[0]) / cross
    u = (qp[0] * r[1] - qp[1] * r[0]) / cross
    return t, u


def _dist_point_seg(pt, a, b) -> float:
    ax, ay = b[0] - a[0], b[1] - a[1]
    L2 = ax * ax + ay * ay
    if L2 <= 0:
        return math.dist(pt, a)
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * ax + (pt[1] - a[1]) * ay) / L2))
    return math.dist(pt, (a[0] + t * ax, a[1] + t * ay))


def trim_overhangs(fp: NormalizedFloorplan, max_m: float = OVERHANG_MAX_M) -> int:
    """Cut free wall ends that run past a crossing wall back to its outer face.

    In place; wall indexes are unchanged (walls only get shorter). Returns the
    number of ends trimmed.
    """
    walls = fp.walls
    segs = [((w.start.x, w.start.y), (w.end.x, w.end.y), w.thickness_m or DEFAULT_T)
            for w in walls]
    jamb_points = [(p.x, p.y) for o in fp.openings for p in (o.start, o.end)]
    trimmed = 0
    for i, wall in enumerate(walls):
        for end_attr in ("start", "end"):
            a, b, _ = segs[i]
            end, other = (a, b) if end_attr == "start" else (b, a)
            length = math.dist(a, b)
            if length < 1e-6:
                break
            direction = ((other[0] - end[0]) / length, (other[1] - end[1]) / length)  # inward
            if any(math.dist(end, j) <= JAMB_TOL_M for j in jamb_points):
                continue
            best = None
            for k, (c, d, tk) in enumerate(segs):
                if k == i:
                    continue
                sk = (d[0] - c[0], d[1] - c[1])
                lk = math.hypot(*sk)
                if lk < 1e-6:
                    continue
                # Only crossing walls, not ones running alongside.
                if abs(direction[0] * sk[0] + direction[1] * sk[1]) / lk > 0.5:
                    continue
                hit = _seg_intersection(end, direction, c, sk)
                if hit is None:
                    continue
                t, u = hit
                reach = tk / 2 + 0.05
                if not (-reach / lk <= u <= 1 + reach / lk):
                    continue  # the crossing wall does not get that far
                # Distance from the end to the crossing wall's outer face.
                cut = t - tk / 2
                if cut <= 0.03 or t > max_m + tk / 2 or t >= length - 0.05:
                    continue
                if best is None or t < best[0]:
                    best = (t, cut, k)
            if best is None:
                continue
            t, cut, k = best
            # A free end only: no third wall meets the overhang itself.
            c_end = (end[0] + direction[0] * cut * 0.5, end[1] + direction[1] * cut * 0.5)
            if any(m not in (i, best[2]) and
                   _dist_point_seg(end, segs[m][0], segs[m][1]) <= segs[m][2] / 2 + FREE_END_TOL_M
                   for m in range(len(segs))):
                continue
            if any(m not in (i, best[2]) and
                   _dist_point_seg(c_end, segs[m][0], segs[m][1]) <= segs[m][2] / 2
                   for m in range(len(segs))):
                continue
            new = Point(x=round(end[0] + direction[0] * cut, 4), y=round(end[1] + direction[1] * cut, 4))
            setattr(wall, end_attr, new)
            if end_attr == "start":
                segs[i] = ((new.x, new.y), b, segs[i][2])
            else:
                segs[i] = (a, (new.x, new.y), segs[i][2])
            trimmed += 1
    return trimmed


def close_gaps(fp: NormalizedFloorplan, max_m: float = GAP_MAX_M) -> int:
    """Extend free wall ends that stop just short of a crossing wall.

    In place; wall indexes are unchanged (walls only get longer). The end is
    moved to the crossing wall's centre line, so the two meet in a filled
    junction. Returns the number of ends extended.
    """
    walls = fp.walls
    segs = [((w.start.x, w.start.y), (w.end.x, w.end.y), w.thickness_m or DEFAULT_T)
            for w in walls]
    openings = [((o.start.x, o.start.y), (o.end.x, o.end.y)) for o in fp.openings]
    closed = 0
    for i, wall in enumerate(walls):
        for end_attr in ("start", "end"):
            a, b, ti = segs[i]
            end, other = (a, b) if end_attr == "start" else (b, a)
            length = math.dist(a, b)
            if length < 0.3:
                break
            # Already joined: another wall reaches this end.
            if any(k != i and _dist_point_seg(end, c, d) <= tk / 2 + FREE_END_TOL_M
                   for k, (c, d, tk) in enumerate(segs)):
                continue
            outward = ((end[0] - other[0]) / length, (end[1] - other[1]) / length)
            best = None
            for k, (c, d, tk) in enumerate(segs):
                if k == i:
                    continue
                sk = (d[0] - c[0], d[1] - c[1])
                lk = math.hypot(*sk)
                if lk < 1e-6:
                    continue
                # Crossing walls only (at least 60 degrees); a collinear break is
                # more likely a doorway.
                if abs(outward[0] * sk[0] + outward[1] * sk[1]) / lk > 0.5:
                    continue
                hit = _seg_intersection(end, outward, c, sk)
                if hit is None:
                    continue
                t, u = hit
                reach = tk / 2 + 0.05
                if t <= 0 or not (-reach / lk <= u <= 1 + reach / lk):
                    continue
                gap = t - tk / 2
                if gap <= 0.02 or gap > max_m:
                    continue
                if best is None or t < best[0]:
                    best = (t, k)
            if best is None:
                continue
            t, k = best
            new = (end[0] + outward[0] * t, end[1] + outward[1] * t)
            # Leave it open when a door or window sits in the gap.
            mid = ((end[0] + new[0]) / 2, (end[1] + new[1]) / 2)
            if any(_dist_point_seg(mid, oa, ob) <= 0.12 or
                   _dist_point_seg(oa, end, new) <= 0.1 or _dist_point_seg(ob, end, new) <= 0.1
                   for oa, ob in openings):
                continue
            # Nor bridge it if the way passes through a third wall.
            if any(m not in (i, k) and _dist_point_seg(mid, segs[m][0], segs[m][1]) <= segs[m][2] / 2
                   for m in range(len(segs))):
                continue
            point = Point(x=round(new[0], 4), y=round(new[1], 4))
            setattr(wall, end_attr, point)
            if end_attr == "start":
                segs[i] = ((point.x, point.y), b, ti)
            else:
                segs[i] = (a, (point.x, point.y), ti)
            closed += 1
    return closed


GAP_DOOR_M = (0.6, 1.6)   # a gap between two walls or windows in line that can hold a door
DOOR_MAX_M = 1.2  # a door turned onto its wall keeps at most this width


def _lines(fp: NormalizedFloorplan, skip):
    """Wall centrelines, plus window lines (outer walls are often all window)."""
    for index, wall in enumerate(fp.walls):
        yield ("wall", index, (wall.start.x, wall.start.y), (wall.end.x, wall.end.y))
    for index, other in enumerate(fp.openings):
        if other is not skip and other.kind == "window":
            yield ("window", index, (other.start.x, other.start.y), (other.end.x, other.end.y))


def _gap_lines(fp: NormalizedFloorplan, skip):
    """Doorway-sized stretches between two walls or windows on one line."""
    pieces = [(c, d) for _, _, c, d in _lines(fp, skip) if math.dist(c, d) > 0.2]
    for n, (c, d) in enumerate(pieces):
        length = math.dist(c, d)
        s_ = ((d[0] - c[0]) / length, (d[1] - c[1]) / length)
        for e, f in pieces[n + 1:]:
            if _angle(s_, e, f) > 5.0:
                continue
            offs = [abs((q[0] - c[0]) * s_[1] - (q[1] - c[1]) * s_[0]) for q in (e, f)]
            if max(offs) > 0.15:
                continue
            lo, hi = sorted((q[0] - c[0]) * s_[0] + (q[1] - c[1]) * s_[1] for q in (e, f))
            a, b = (length, lo) if lo > length else (hi, 0.0)
            if GAP_DOOR_M[0] <= b - a <= GAP_DOOR_M[1]:
                yield tuple((c[0] + s_[0] * t, c[1] + s_[1] * t) for t in (a, b))


def _angle(r, c, d) -> float:
    """Angle in degrees (0-90) between direction r and line c-d."""
    lw = math.dist(c, d)
    s_ = ((d[0] - c[0]) / lw, (d[1] - c[1]) / lw)
    return math.degrees(math.acos(min(1.0, abs(r[0] * s_[0] + r[1] * s_[1]))))


def align_crossing_openings(fp: NormalizedFloorplan, min_angle_deg: float = 45.0) -> int:
    """Turn openings that cross a wall (or a window) steeply to lie along it.

    A door turned onto a window's line takes that stretch from the window.
    Returns how many were turned.
    """
    turned = 0
    for opening in fp.openings:
        p = (opening.start.x, opening.start.y)
        q = (opening.end.x, opening.end.y)
        length = math.dist(p, q)
        if length < 1e-6:
            continue
        r = ((q[0] - p[0]) / length, (q[1] - p[1]) / length)
        lines = list(_lines(fp, opening))
        # An opening square to the walls that only reaches into a wall at one
        # end (a doorway ending at a corner) does not cross it; a skewed one
        # is turned wherever it meets a wall.
        square = any(_angle(r, c, d) < 3.0 or _angle(r, c, d) > 87.0
                     for _, _, c, d in lines if math.dist(c, d) > 1e-6)
        margin = min(0.25, 0.25 * length) if square else 0.0
        best = None
        if opening.kind == "door":
            lines += [("gap", None, c, d) for c, d in _gap_lines(fp, opening)]
        for kind, index, c, d in lines:
            lw = math.dist(c, d)
            if lw < 1e-6:
                continue
            s_ = ((d[0] - c[0]) / lw, (d[1] - c[1]) / lw)
            angle = math.degrees(math.acos(min(1.0, abs(r[0] * s_[0] + r[1] * s_[1]))))
            if angle < min_angle_deg:
                continue
            hit = _seg_intersection(p, r, c, s_)
            if hit is None:
                continue
            t, u = hit
            if not (margin <= t <= length - margin and -0.05 <= u <= lw + 0.05):
                continue  # does not actually cross it
            score = (kind != "window", angle)
            if best is None or score > best[0]:
                best = (score, kind, index, c, s_, u, lw)
        if best is None:
            continue
        _, kind, index, c, s_, u, lw = best
        width = min(opening.width_m, DOOR_MAX_M) if opening.kind == "door" else opening.width_m
        if kind == "gap":
            width = lw                          # the door fills its gap
        half = width / 2
        if kind != "window":
            u = min(max(u, half), lw - half) if lw > 2 * half else lw / 2
        cx, cy = c[0] + s_[0] * u, c[1] + s_[1] * u
        opening.start = Point(x=round(cx - s_[0] * half, 4), y=round(cy - s_[1] * half, 4))
        opening.end = Point(x=round(cx + s_[0] * half, 4), y=round(cy + s_[1] * half, 4))
        opening.width_m = round(width, 3)
        if kind != "gap":
            opening.wall_index = index if kind == "wall" else fp.openings[index].wall_index
        turned += 1
    if turned:
        _cut_windows_under_doors(fp)
    return turned


def _along(o, origin, axis):
    a = (o.start.x - origin[0]) * axis[0] + (o.start.y - origin[1]) * axis[1]
    b = (o.end.x - origin[0]) * axis[0] + (o.end.y - origin[1]) * axis[1]
    return min(a, b), max(a, b)


def _collinear(o1, o2, tol=0.15):
    p = (o1.start.x, o1.start.y)
    d = (o1.end.x - p[0], o1.end.y - p[1])
    L = math.hypot(*d)
    if L < 1e-6:
        return None
    axis = (d[0] / L, d[1] / L)
    e = (o2.end.x - o2.start.x, o2.end.y - o2.start.y)
    L2 = math.hypot(*e)
    if L2 < 1e-6 or abs(axis[0] * e[0] + axis[1] * e[1]) / L2 < 0.97:
        return None
    for pt in (o2.start, o2.end):
        off = abs((pt.x - p[0]) * axis[1] - (pt.y - p[1]) * axis[0])
        if off > tol:
            return None
    return p, axis


def _set_span(o, origin, axis, lo, hi):
    o.start = Point(x=round(origin[0] + axis[0] * lo, 4), y=round(origin[1] + axis[1] * lo, 4))
    o.end = Point(x=round(origin[0] + axis[0] * hi, 4), y=round(origin[1] + axis[1] * hi, 4))
    o.width_m = round(hi - lo, 3)


def _cut_windows_under_doors(fp: NormalizedFloorplan, min_keep_m: float = 0.4) -> None:
    keep = []
    for window in fp.openings:
        if window.kind != "window":
            keep.append(window)
            continue
        alive = True
        for door in fp.openings:
            if door.kind != "door":
                continue
            line = _collinear(window, door)
            if line is None:
                continue
            origin, axis = line
            w0, w1 = _along(window, origin, axis)
            d0, d1 = _along(door, origin, axis)
            if d1 <= w0 or d0 >= w1:
                continue
            left, right = d0 - w0, w1 - d1
            if max(left, right) < min_keep_m:
                alive = False
                break
            if left >= right:
                _set_span(window, origin, axis, w0, d0)
            else:
                _set_span(window, origin, axis, d1, w1)
        if alive:
            keep.append(window)
    fp.openings = keep


def merge_overlapping_windows(fp: NormalizedFloorplan) -> int:
    """Windows drawn on top of each other on one line become one. Returns merges."""
    merged = 0
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(fp.openings):
            if a.kind != "window":
                continue
            for j in range(i + 1, len(fp.openings)):
                b = fp.openings[j]
                if b.kind != "window":
                    continue
                line = _collinear(a, b)
                if line is None:
                    continue
                origin, axis = line
                a0, a1 = _along(a, origin, axis)
                b0, b1 = _along(b, origin, axis)
                if min(a1, b1) - max(a0, b0) < 0.02:
                    continue  # touching or apart: separate windows
                _set_span(a, origin, axis, min(a0, b0), max(a1, b1))
                a.confidence = max(a.confidence, b.confidence)
                if a.wall_index is None:
                    a.wall_index = b.wall_index
                del fp.openings[j]
                merged += 1
                changed = True
                break
            if changed:
                break
    return merged


def bridge_openings(fp: NormalizedFloorplan, max_m: float = BRIDGE_MAX_M) -> int:
    """Fill short gaps at the ends of doors and windows with wall pieces.

    For each end of an opening, look along the opening's line for the next
    thing: another opening in line, a wall running on in line, or the face of
    a crossing wall. If it is more than 2 cm and at most max_m away, a wall
    piece is added across the gap (to the crossing wall's centre line, so the
    corner is filled). An opening with no wall gets the new piece as its wall.
    Walls are only appended, so existing indexes stay valid. Returns the
    number of pieces added.
    """
    added = 0
    for opening in fp.openings:
        a = (opening.start.x, opening.start.y)
        b = (opening.end.x, opening.end.y)
        length = math.dist(a, b)
        if length < 0.2:
            continue
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        host = (fp.walls[opening.wall_index]
                if opening.wall_index is not None and opening.wall_index < len(fp.walls) else None)
        for end, sign in ((a, -1.0), (b, 1.0)):
            d = (u[0] * sign, u[1] * sign)
            best = None   # (distance to the thing, distance to stop the new wall at, thickness)

            def consider(dist, stop, thick):
                nonlocal best
                if best is None or dist < best[0]:
                    best = (dist, stop, thick)

            for other in fp.openings:
                if other is opening:
                    continue
                for q in ((other.start.x, other.start.y), (other.end.x, other.end.y)):
                    along = (q[0] - end[0]) * d[0] + (q[1] - end[1]) * d[1]
                    off = abs((q[0] - end[0]) * d[1] - (q[1] - end[1]) * d[0])
                    if along > -0.05 and off <= 0.15:
                        consider(max(along, 0.0), max(along, 0.0), None)
            for wall in fp.walls:
                c = (wall.start.x, wall.start.y)
                e = (wall.end.x, wall.end.y)
                lw = math.dist(c, e)
                if lw < 1e-6:
                    continue
                t = wall.thickness_m or DEFAULT_T
                w = ((e[0] - c[0]) / lw, (e[1] - c[1]) / lw)
                cos = abs(w[0] * d[0] + w[1] * d[1])
                if cos > 0.98:   # in line: distance to its nearest point ahead
                    off = abs((c[0] - end[0]) * d[1] - (c[1] - end[1]) * d[0])
                    if off > max(t / 2, 0.15):
                        continue
                    lo, hi = sorted(((p[0] - end[0]) * d[0] + (p[1] - end[1]) * d[1]) for p in (c, e))
                    if hi < -0.05:
                        continue  # behind this end
                    dist = max(lo, 0.0)
                    consider(dist, dist, t)
                elif cos < 0.5:  # crossing: its face along this line
                    hit = _seg_intersection(end, d, c, (e[0] - c[0], e[1] - c[1]))
                    if hit is None:
                        continue
                    along, pos = hit
                    reach = (t / 2 + 0.05) / lw
                    if along <= -0.05 or not (-reach <= pos <= 1 + reach):
                        continue
                    consider(max(along - t / 2, 0.0), max(along, 0.0), t)
            if best is None or not (0.02 < best[0] <= max_m):
                continue
            stop = best[1] + 0.02
            thick = (host.thickness_m if host is not None and host.thickness_m else None) \
                or best[2] or DEFAULT_T
            new_end = (end[0] + d[0] * stop, end[1] + d[1] * stop)
            fp.walls.append(Wall(start=Point(x=round(end[0], 4), y=round(end[1], 4)),
                                 end=Point(x=round(new_end[0], 4), y=round(new_end[1], 4)),
                                 thickness_m=thick))
            if opening.wall_index is None:
                opening.wall_index = len(fp.walls) - 1
                host = fp.walls[-1]
            added += 1
    return added


def tidy(fp: NormalizedFloorplan) -> list[str]:
    """Run both passes; returns warnings describing what changed."""
    notes = []
    merged = merge_overlapping_windows(fp)
    if merged:
        notes.append(f"Merged {merged} window(s) drawn on top of another.")
    turned = align_crossing_openings(fp)
    if turned:
        notes.append(f"Turned {turned} door(s)/window(s) that crossed a wall to lie along it.")
    joined = close_gaps(fp)
    if joined:
        notes.append(f"Closed {joined} small gap(s) where a wall stopped short of the wall "
                     f"it meets (under {GAP_MAX_M:g} m; wider gaps are left as doorways).")
    bridged = bridge_openings(fp)
    if bridged:
        notes.append(f"Filled {bridged} short gap(s) beside doors/windows with wall "
                     f"(under {BRIDGE_MAX_M:g} m), so rows of openings sit in a wall.")
    trimmed = trim_overhangs(fp)
    if trimmed:
        notes.append(f"Trimmed {trimmed} wall end(s) running past a corner "
                     "(log-corner overhangs or scan overshoot).")
    return notes
