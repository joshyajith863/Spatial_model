"""A realistic test floor plan with known ground truth, drawn two ways.

One geometry (metres, y-up) is rendered as:

* a PNG the way CubiCasa-style plans draw it: solid thick walls with gaps,
  doors as a thin leaf + quarter swing arc, windows as thin parallel lines across
  the wall gap, plus room text, furniture and a dimension line as distractors;
* a DXF the way CAD exports usually draw it: double-line walls on ``A-WALL``,
  doors as ``INSERT`` blocks on ``A-DOOR`` (leaf + arc), windows as blocks on
  ``A-GLAZ``.

Ground truth (``WALLS``, ``DOORS``, ``WINDOWS``, ``ROOMS``) lets tests score the
parsers instead of only checking that they return *something*.

    +----------------------+-----------+
    |                      |  Bedroom  |      10 x 7 m
    |       Living         |           |
    |                      +--door--+--+
    |                     door Kitchen| Bath (window on east wall)
    +--front door----------+----------+--+
"""
from __future__ import annotations

import math

EXTERIOR_T = 0.25
INTERIOR_T = 0.12
PPM = 50  # PNG pixels per metre
MARGIN_M = 1.2

# (start, end, thickness) centrelines; openings are cut from these.
WALLS = [
    ((0.0, 0.0), (10.0, 0.0), EXTERIOR_T),
    ((10.0, 0.0), (10.0, 7.0), EXTERIOR_T),
    ((10.0, 7.0), (0.0, 7.0), EXTERIOR_T),
    ((0.0, 7.0), (0.0, 0.0), EXTERIOR_T),
    ((6.0, 0.0), (6.0, 7.0), INTERIOR_T),
    ((6.0, 3.5), (10.0, 3.5), INTERIOR_T),
    ((8.5, 0.0), (8.5, 3.5), INTERIOR_T),
]

# Openings: (wall index, along-wall start/end coordinate, hinge side)
DOORS = [
    {"wall": 0, "span": (2.0, 3.0)},   # front door, exterior south wall
    {"wall": 4, "span": (1.0, 1.9)},   # living <-> kitchen
    {"wall": 5, "span": (7.0, 7.9)},   # kitchen <-> bedroom
    {"wall": 6, "span": (2.2, 2.9)},   # kitchen <-> bath
]
WINDOWS = [
    {"wall": 2, "span": (1.5, 3.0)},   # living, north
    {"wall": 2, "span": (7.5, 9.0)},   # bedroom, north
    {"wall": 3, "span": (3.0, 4.5)},   # living, west
    {"wall": 1, "span": (1.0, 2.2)},   # bath, east
]
ROOMS = {
    "Living": (0.0, 0.0, 6.0, 7.0),
    "Bedroom": (6.0, 3.5, 10.0, 7.0),
    "Kitchen": (6.0, 0.0, 8.5, 3.5),
    "Bath": (8.5, 0.0, 10.0, 3.5),
}


def _axis(wall_index):
    (ax, ay), (bx, by), t = WALLS[wall_index]
    horizontal = abs(ay - by) < 1e-9
    return horizontal, (ay if horizontal else ax), t


def opening_endpoints(opening):
    """Ground-truth opening as ((x0, y0), (x1, y1)) on the wall centreline."""
    horizontal, fixed, _ = _axis(opening["wall"])
    s0, s1 = opening["span"]
    return ((s0, fixed), (s1, fixed)) if horizontal else ((fixed, s0), (fixed, s1))


def wall_polygons():
    """Shapely polygons of the walls with door/window gaps removed."""
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union

    solids = [
        LineString([a, b]).buffer(t / 2.0, cap_style=2, join_style=2)
        for a, b, t in WALLS
    ]
    # Square off the exterior corners (flat caps leave a notch there).
    h = EXTERIOR_T / 2.0
    solids += [box(x - h, y - h, x + h, y + h) for x, y in ((0, 0), (10, 0), (10, 7), (0, 7))]
    cuts = []
    for opening in DOORS + WINDOWS:
        (x0, y0), (x1, y1) = opening_endpoints(opening)
        _, _, t = _axis(opening["wall"])
        cuts.append(LineString([(x0, y0), (x1, y1)]).buffer(t / 2.0 + 0.01, cap_style=2))
    return unary_union(solids).difference(unary_union(cuts))


# ---------------------------------------------------------------------------
# PNG
# ---------------------------------------------------------------------------
def write_png(path, ppm: int = PPM) -> str:
    import cv2
    import numpy as np

    width = int((10.0 + 2 * MARGIN_M) * ppm)
    height = int((7.0 + 2 * MARGIN_M) * ppm)
    img = np.full((height, width, 3), 255, np.uint8)

    def px(x, y):
        return (int(round((x + MARGIN_M) * ppm)), int(round(height - (y + MARGIN_M) * ppm)))

    black, thin = (0, 0, 0), max(1, ppm // 25)
    polys = wall_polygons()
    for poly in getattr(polys, "geoms", [polys]):
        ring = np.array([px(x, y) for x, y in poly.exterior.coords], np.int32)
        cv2.fillPoly(img, [ring], black)

    for door in DOORS:
        (x0, y0), (x1, y1) = opening_endpoints(door)
        width_m = math.hypot(x1 - x0, y1 - y0)
        horizontal, _, _ = _axis(door["wall"])
        # Leaf swings into +y for horizontal walls and +x for vertical walls.
        leaf = (x0, y0 + width_m) if horizontal else (x0 + width_m, y0)
        cv2.line(img, px(x0, y0), px(*leaf), black, thin)
        pts = []
        for k in range(21):
            a = math.radians(90.0 * k / 20)
            if horizontal:
                pts.append(px(x0 + width_m * math.cos(a), y0 + width_m * math.sin(a)))
            else:
                pts.append(px(x0 + width_m * math.sin(a), y0 + width_m * math.cos(a)))
        cv2.polylines(img, [np.array(pts, np.int32)], False, black, thin)

    for window in WINDOWS:
        (x0, y0), (x1, y1) = opening_endpoints(window)
        horizontal, _, t = _axis(window["wall"])
        for off in (-t / 2.0, 0.0, t / 2.0):
            if horizontal:
                cv2.line(img, px(x0, y0 + off), px(x1, y1 + off), black, thin)
            else:
                cv2.line(img, px(x0 + off, y0), px(x1 + off, y1), black, thin)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for name, (rx0, ry0, rx1, ry1) in ROOMS.items():
        x, y = px((rx0 + rx1) / 2 - 0.5, (ry0 + ry1) / 2)
        cv2.putText(img, name, (x, y), font, ppm / 110.0, black, 1, cv2.LINE_AA)
    # Furniture (sofa, table, bed) in thin strokes.
    for (fx0, fy0, fx1, fy1) in ((0.6, 4.6, 2.8, 5.5), (3.4, 1.5, 4.6, 2.5), (7.2, 4.8, 9.2, 6.6)):
        cv2.rectangle(img, px(fx0, fy0), px(fx1, fy1), black, thin)
    # Dimension line under the plan.
    cv2.line(img, px(0, -0.7), px(10, -0.7), black, 1)
    for x in (0.0, 6.0, 10.0):
        cv2.line(img, px(x, -0.85), px(x, -0.55), black, 1)
    cv2.putText(img, "6000", px(2.6, -0.6), font, ppm / 130.0, black, 1, cv2.LINE_AA)

    assert cv2.imwrite(str(path), img)
    return str(path)


# ---------------------------------------------------------------------------
# DXF
# ---------------------------------------------------------------------------
def write_dxf(path, use_blocks: bool = True) -> str:
    """Double-line walls; doors/windows as blocks (or loose entities on their layers)."""
    import ezdxf

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6  # metres
    msp = doc.modelspace()
    for layer in ("A-WALL", "A-DOOR", "A-GLAZ", "A-TEXT", "A-FURN"):
        doc.layers.add(layer)

    polys = wall_polygons()
    for poly in getattr(polys, "geoms", [polys]):
        for ring in [poly.exterior, *poly.interiors]:
            coords = list(ring.coords)
            for a, b in zip(coords, coords[1:]):
                msp.add_line(a, b, dxfattribs={"layer": "A-WALL"})

    if use_blocks:
        door = doc.blocks.new("DOOR_SWING")  # unit door, 1 m wide, hinge at origin
        door.add_line((0, 0), (0, 1))
        door.add_arc((0, 0), 1.0, 0, 90)
        win = doc.blocks.new("WINDOW_STD")  # unit window, 1 m long, 1 m deep
        for y in (-0.5, 0.0, 0.5):
            win.add_line((0, y), (1, y))

    for opening in DOORS:
        (x0, y0), (x1, y1) = opening_endpoints(opening)
        width_m = math.hypot(x1 - x0, y1 - y0)
        horizontal, _, _ = _axis(opening["wall"])
        rotation = 0.0 if horizontal else 90.0
        if use_blocks:
            # Leaf at +90deg from the wall: for a vertical wall rotate so the wall
            # runs along the block's x axis and the leaf points to -x (mirror).
            if horizontal:
                msp.add_blockref("DOOR_SWING", (x0, y0), dxfattribs={
                    "layer": "A-DOOR", "xscale": width_m, "yscale": width_m})
            else:
                msp.add_blockref("DOOR_SWING", (x0, y0), dxfattribs={
                    "layer": "A-DOOR", "xscale": width_m, "yscale": -width_m,
                    "rotation": rotation})
        else:
            # Loose entities: a leaf line plus a bare ARC (no block), hinge at x0,y0.
            leaf = (x0, y0 + width_m) if horizontal else (x0 + width_m, y0)
            msp.add_line((x0, y0), leaf, dxfattribs={"layer": "A-DOOR"})
            msp.add_arc((x0, y0), width_m, 0, 90, dxfattribs={"layer": "A-DOOR"})

    for opening in WINDOWS:
        (x0, y0), (x1, y1) = opening_endpoints(opening)
        length = math.hypot(x1 - x0, y1 - y0)
        horizontal, _, t = _axis(opening["wall"])
        if use_blocks:
            msp.add_blockref("WINDOW_STD", (x0, y0), dxfattribs={
                "layer": "A-GLAZ", "xscale": length, "yscale": t,
                "rotation": 0.0 if horizontal else 90.0})
        else:
            for off in (-t / 2, 0.0, t / 2):
                a = (x0, y0 + off) if horizontal else (x0 + off, y0)
                b = (x1, y1 + off) if horizontal else (x1 + off, y1)
                msp.add_line(a, b, dxfattribs={"layer": "A-GLAZ"})

    for name, (rx0, ry0, rx1, ry1) in ROOMS.items():
        msp.add_text(name, height=0.25, dxfattribs={"layer": "A-TEXT"}).set_placement(
            ((rx0 + rx1) / 2 - 0.4, (ry0 + ry1) / 2))
    msp.add_lwpolyline([(0.6, 4.6), (2.8, 4.6), (2.8, 5.5), (0.6, 5.5)], close=True,
                       dxfattribs={"layer": "A-FURN"})
    doc.saveas(path)
    return str(path)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def match_openings(found, truth, tolerance_m: float = 0.3, offset=(0.0, 0.0)):
    """Pair detected openings with ground truth by midpoint; return
    (matched [(truth, found)], missed truth, extra found).

    `offset` is subtracted from detections (a PNG's plan origin is the image
    corner, MARGIN_M outside the building)."""
    remaining = list(found)
    matched, missed = [], []
    for item in truth:
        (x0, y0), (x1, y1) = opening_endpoints(item)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        best, best_d = None, tolerance_m
        for cand in remaining:
            cx = (cand.start.x + cand.end.x) / 2 - offset[0]
            cy = (cand.start.y + cand.end.y) / 2 - offset[1]
            d = math.hypot(cx - mx, cy - my)
            if d <= best_d:
                best, best_d = cand, d
        if best is None:
            missed.append(item)
        else:
            remaining.remove(best)
            matched.append((item, best))
    return matched, missed, remaining


def write_dxf_single_line(path, door_arcs: bool = True) -> str:
    """Single-line (centreline) walls in millimetres; door gaps only.

    Doors are bare ARCs on layer "0" (no block, no door layer); windows are a
    polyline on a ``FENSTER`` layer drawn over the unbroken wall. Set
    `door_arcs=False` for a plan whose door gaps carry no door entity at all.
    """
    import ezdxf
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # mm
    msp = doc.modelspace()
    doc.layers.add("WALLS")
    doc.layers.add("FENSTER")

    def mm(p):
        return (p[0] * 1000.0, p[1] * 1000.0)

    cuts = unary_union([
        LineString(opening_endpoints(d)).buffer(0.001, cap_style=2) for d in DOORS
    ])
    for a, b, _t in WALLS:
        remaining = LineString([a, b]).difference(cuts)
        for part in getattr(remaining, "geoms", [remaining]):
            coords = list(part.coords)
            msp.add_line(mm(coords[0]), mm(coords[-1]), dxfattribs={"layer": "WALLS"})
    if door_arcs:
        for door in DOORS:
            (x0, y0), (x1, y1) = opening_endpoints(door)
            msp.add_arc(mm((x0, y0)), math.hypot(x1 - x0, y1 - y0) * 1000.0, 0, 90)
    for window in WINDOWS:
        a, b = opening_endpoints(window)
        msp.add_lwpolyline([mm(a), mm(b)], dxfattribs={"layer": "FENSTER"})
    doc.saveas(path)
    return str(path)
