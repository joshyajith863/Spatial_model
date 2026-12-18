"""An assumed roof that follows the building's outline.

Plans do not show the roof, so this is a stand-in for walking through in VR:
a hipped roof over every wing of the house. The outline is squared up to its
main direction and covered by its largest rectangles ("wings"). Each wing
gets a hip roof, and the roof is the highest of them at every point. Where
two wings meet, that gives the valleys a builder would make. Wide wings get a
flat top, so a big house does not grow a tall pyramid.

Everything is planar faces clipped against each other in plan (shapely), so
the result is one clean surface with no faces poking through.
"""

from __future__ import annotations

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

MAX_WINGS = 24


def _main_angle(outline) -> float:
    """Direction of the longest run of outline edges, in degrees (mod 90)."""
    polys = list(outline.geoms) if isinstance(outline, MultiPolygon) else [outline]
    edges: list[tuple[float, float]] = []  # (angle mod 90, length)
    for poly in polys:
        coords = np.asarray(poly.exterior.coords)
        for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
            length = float(np.hypot(x1 - x0, y1 - y0))
            if length > 1e-6:
                edges.append((float(np.degrees(np.arctan2(y1 - y0, x1 - x0))) % 90.0, length))
    if not edges:
        return 0.0

    def gap(a: float, b: float) -> float:
        d = abs(a - b) % 90.0
        return min(d, 90.0 - d)

    # The direction with the most wall length within 3 degrees of it...
    best = max((a for a, _ in edges), key=lambda c: sum(w for a, w in edges if gap(a, c) <= 3.0))
    # ...refined to the length-weighted mean of those edges.
    near = [(a, w) for a, w in edges if gap(a, best) <= 3.0]
    offset = sum(((a - best + 45.0) % 90.0 - 45.0) * w for a, w in near) / sum(w for _, w in near)
    return (best + offset) % 90.0


def _merge(values: list[float], tol: float) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if out and v - out[-1] < tol:
            continue
        out.append(v)
    return out


def _wings(shape, tol: float) -> list[tuple[float, float, float, float]]:
    """Largest axis-aligned rectangles that fit in `shape` (already squared up),
    built on a grid of the outline's own coordinates."""
    polys = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    xs, ys = [], []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            c = np.asarray(ring.coords)
            xs += list(c[:, 0])
            ys += list(c[:, 1])
    xs, ys = _merge(xs, tol), _merge(ys, tol)
    if len(xs) < 2 or len(ys) < 2:
        return []
    nx, ny = len(xs) - 1, len(ys) - 1
    inside = np.zeros((nx, ny), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            cell = box(xs[i], ys[j], xs[i + 1], ys[j + 1])
            inside[i, j] = shape.intersection(cell).area >= 0.5 * cell.area

    def full(i0, i1, j0, j1):
        return inside[i0:i1, j0:j1].all()

    rects: set[tuple[int, int, int, int]] = set()
    for i in range(nx):
        for j in range(ny):
            if not inside[i, j]:
                continue
            # Grow along x first, then y; and y first, then x: the two wings
            # through this cell.
            for order in ("xy", "yx"):
                i0, i1, j0, j1 = i, i + 1, j, j + 1
                for axis in order * 2:
                    if axis == "x":
                        while i0 > 0 and full(i0 - 1, i0, j0, j1):
                            i0 -= 1
                        while i1 < nx and full(i1, i1 + 1, j0, j1):
                            i1 += 1
                    else:
                        while j0 > 0 and full(i0, i1, j0 - 1, j0):
                            j0 -= 1
                        while j1 < ny and full(i0, i1, j1, j1 + 1):
                            j1 += 1
                rects.add((i0, i1, j0, j1))
    # Drop rectangles inside another one.
    keep = [r for r in rects
            if not any(o != r and o[0] <= r[0] and o[1] >= r[1] and o[2] <= r[2] and o[3] >= r[3]
                       for o in rects)]
    out = [(xs[a], ys[c], xs[b], ys[d]) for a, b, c, d in keep]
    # Thin slivers (a jog in the wall line) are not wings.
    return [r for r in out if min(r[2] - r[0], r[3] - r[1]) >= max(1.0, 2 * tol)]


def _faces(rect, overhang: float, slope: float, eave: float, max_rise: float):
    """Planar faces of one hip roof: (plan polygon, (a, b, c)) with z = a x + b y + c."""
    x0, y0, x1, y1 = rect
    x0, y0, x1, y1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    w, h = x1 - x0, y1 - y0
    s = min(w / 2, h / 2, max_rise / slope + overhang)
    ix0, iy0, ix1, iy1 = x0 + s, y0 + s, x1 - s, y1 - s
    faces = [
        (Polygon([(x0, y0), (x1, y0), (ix1, iy0), (ix0, iy0)]), (0.0, slope, eave - slope * y0)),
        (Polygon([(x1, y0), (x1, y1), (ix1, iy1), (ix1, iy0)]), (-slope, 0.0, eave + slope * x1)),
        (Polygon([(x1, y1), (x0, y1), (ix0, iy1), (ix1, iy1)]), (0.0, -slope, eave + slope * y1)),
        (Polygon([(x0, y1), (x0, y0), (ix0, iy0), (ix0, iy1)]), (slope, 0.0, eave - slope * x0)),
    ]
    if ix1 - ix0 > 1e-6 and iy1 - iy0 > 1e-6:
        faces.append((box(ix0, iy0, ix1, iy1), (0.0, 0.0, eave + slope * s)))
    out = []
    for poly, plane in faces:
        # A hip end is a triangle: drop the corner the ridge collapsed onto.
        pts = []
        for pt in poly.exterior.coords[:-1]:
            if not pts or np.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) > 1e-9:
                pts.append(pt)
        if len(pts) > 1 and np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-9:
            pts.pop()
        if len(pts) >= 3:
            clean = Polygon(pts)
            if clean.is_valid and clean.area > 1e-9:
                out.append((clean, plane))
    return out


def _above(poly: Polygon, plane_g, plane_f, eps: float = 1e-6):
    """Part of `poly` (a face of roof G) where G is higher than plane F."""
    a = plane_g[0] - plane_f[0]
    b = plane_g[1] - plane_f[1]
    c = plane_g[2] - plane_f[2]
    if abs(a) < 1e-12 and abs(b) < 1e-12:
        return poly if c > eps else None
    # Clip poly to a x + b y + c > eps (Sutherland-Hodgman against one line).
    pts = list(poly.exterior.coords)[:-1]
    out = []
    for k, p in enumerate(pts):
        q = pts[(k + 1) % len(pts)]
        vp = a * p[0] + b * p[1] + c - eps
        vq = a * q[0] + b * q[1] + c - eps
        if vp > 0:
            out.append(p)
        if (vp > 0) != (vq > 0):
            t = vp / (vp - vq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    if len(out) < 3:
        return None
    clipped = Polygon(out)
    return clipped if clipped.is_valid and clipped.area > 1e-9 else None


def hip_roof(outline, wall_top: float, pitch_deg: float = 30.0, overhang: float = 0.4,
             max_rise: float = 3.0, tol: float = 0.35) -> tuple[np.ndarray, np.ndarray] | None:
    """Vertices (plan x, y, height) and triangles of a hipped roof over `outline`,
    or None when the outline has no room-sized part."""
    if outline is None or outline.is_empty:
        return None
    angle = _main_angle(outline)
    origin = outline.centroid
    flat = affinity.rotate(outline, -angle, origin=origin)
    # Square up: close small notches, drop spikes and slivers. (Mitred buffers
    # warn on zero-length edges; the result is still right.)
    with np.errstate(all="ignore"):
        flat = flat.buffer(tol, join_style=2).buffer(-2 * tol, join_style=2).buffer(tol, join_style=2)
    flat = flat.simplify(tol / 2)
    if flat.is_empty:
        return None
    wings = _wings(flat, tol)
    while len(wings) > MAX_WINGS and tol < 3:
        tol *= 1.6
        wings = _wings(flat.simplify(tol), tol)
    if not wings:
        return None

    slope = float(np.tan(np.radians(pitch_deg)))
    eave = wall_top - overhang * slope
    faces = [f for r in wings for f in _faces(r, overhang, slope, eave, max_rise)]
    owner = [k for k, r in enumerate(wings) for _ in _faces(r, overhang, slope, eave, max_rise)]

    verts: list[list[float]] = []
    tris: list[list[int]] = []
    for idx, (poly, plane) in enumerate(faces):
        # Remove what another wing covers from above; where two wings share a
        # plane exactly (along a common outer wall), the earlier wing keeps it.
        cover = [g for j, (gp, gplane) in enumerate(faces)
                 if owner[j] != owner[idx] and gp.intersects(poly)
                 for g in [_above(gp, gplane, plane, 1e-6 if owner[j] > owner[idx] else -1e-6)]
                 if g is not None]
        visible = poly.difference(unary_union(cover)) if cover else poly
        parts = list(visible.geoms) if hasattr(visible, "geoms") else [visible]
        for part in parts:
            if not isinstance(part, Polygon) or part.area < 1e-4:
                continue
            try:
                v2, f2 = trimesh.creation.triangulate_polygon(part, engine="earcut")
            except Exception:  # noqa: BLE001 - a degenerate sliver; skip it
                continue
            base = len(verts)
            a, b, c = plane
            for x, y in v2:
                verts.append([x, y, a * x + b * y + c])
            tris += [[base + t[0], base + t[1], base + t[2]] for t in f2]
    if not tris:
        return None
    v = np.asarray(verts, dtype=float)
    # Back to the drawing's own direction.
    th = np.radians(angle)
    ox, oy = origin.x, origin.y
    dx, dy = v[:, 0] - ox, v[:, 1] - oy
    v[:, 0] = ox + dx * np.cos(th) - dy * np.sin(th)
    v[:, 1] = oy + dx * np.sin(th) + dy * np.cos(th)
    f = np.asarray(tris, dtype=int)
    # Face up: every roof face slopes up or is flat, so its normal must point up.
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    f[n[:, 2] < 0] = f[n[:, 2] < 0][:, ::-1]
    return v, f
