"""DXF -> NormalizedFloorplan (vector input only).

Walls, rooms and openings are read from layer and block names:

* walls: any layer containing ``wall`` (``A-WALL``, ``WALLS``...), including
  wall linework nested in blocks;
* rooms: closed polylines on a ``room``/``space``/``area`` layer, otherwise faces
  of the wall network (openings closed, so doorways do not merge rooms);
* doors / windows: ``INSERT`` blocks or loose entities whose block or layer name
  says door (``DOOR``, ``A-DOOR``, ``TUER``...) or window (``WINDOW``, ``WIN``,
  ``A-GLAZ``...), plus bare door-swing ``ARC`` entities anywhere.

Each door/window is placed in the wall gap it sits in (two wall ends facing each
other, see app/parsers/openings.py), which gives an exact width and position.
Gaps that no door/window explains are kept as doors with confidence 0.5, because
an unexplained break in a wall is a passage far more often than not.
"""
from __future__ import annotations

import math
import re

import ezdxf
from ezdxf import path as ezpath
from shapely.geometry import LineString, MultiLineString, Point as SPoint, Polygon
from shapely.ops import polygonize, unary_union

from app.models import NormalizedFloorplan, Opening, Point, Room, Wall
from app.parsers.dxf_names import own_name, room_name, wall_layer_test
from app.parsers.dxf_solid import Text, read_solid
from app.parsers.openings import find_wall_gaps, nearest_wall_index

# ezdxf $INSUNITS code -> metres per unit
UNIT_TO_M = {
    0: None, 1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0,
    7: 1000.0, 8: 2.54e-8, 9: 2.54e-5, 10: 0.9144, 14: 0.1,
}
UNITS_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}
WALL_KEYS = ("wall",)
ROOM_KEYS = ("room", "space", "area")
# Matched against the *start* of each word of a layer/block name, so "WIN1" and
# "A-GLAZ" match but "DRAWING" does not.
DOOR_WORDS = ("door", "tuer", "tür", "porte", "puerta", "deur", "dør", "dorr")
OPENING_WORDS = ("opening", "header", "lintel")     # a door or a window: the drawing says which elsewhere
WINDOW_WORDS = ("window", "win", "glaz", "glass", "fenster", "fenetre", "ventana", "raam")

# Door openings are gaps in the wall linework. Extending each wall end by half a
# typical door closes gaps that carry no door/window entity (0.9 m door).
DOOR_BRIDGE_M = 0.45
MIN_ROOM_AREA_M2 = 1.0
# Wall cavities (between the two lines of a double-line wall) are long, thin faces
# that can exceed the area filter; rooms are wider than this.
MIN_ROOM_WIDTH_M = 0.4

# Openings
MIN_GAP_M = 0.45            # below this a "gap" is a wall junction, not an opening
MAX_GAP_M = 3.0             # wider than any single door/window
UNEXPLAINED_GAP_M = (0.6, 1.3)  # bare gaps in this range become doors
DOOR_ARC_RADIUS_M = (0.5, 1.3)
WALL_MATCH_M = 0.5
ELEMENT_CLUSTER_M = 0.15    # loose door/window entities closer than this are one element
DUPLICATE_M = 0.35          # two openings of one kind closer than this are one opening


def _is(layer: str, keys) -> bool:
    return any(k in layer.lower() for k in keys)


def _words(name: str) -> list[str]:
    return [w for w in re.split(r"[^a-zA-ZäöüåøÄÖÜÅØ]+", name.lower()) if w]


def _opening_kind(*names: str) -> str | None:
    words = [w for name in names if name for w in _words(own_name(name))]
    if any(w.startswith(k) for w in words for k in DOOR_WORDS):
        return "door"
    if any(w.startswith(k) for w in words for k in WINDOW_WORDS):
        return "window"
    return None


def _on_opening_layer(layer: str) -> bool:
    return any(w.startswith(OPENING_WORDS) for w in _words(own_name(layer)))


UNIT_NAMES = {0.001: "millimetres", 0.01: "centimetres", 1.0: "metres", 0.0254: "inches", 0.3048: "feet"}
FEET_INCHES = re.compile(r"\d+\s*'\s*-?\s*\d*|\d+\s*\"")


def _true_scale(msp, scale: float, is_wall) -> float:
    """The stated scale, or the one that makes this a building when the stated one cannot be:
    walls 2 to 150 m across, doors with a leaf of 0.45 to 1.35 m."""
    xs, ys, leaves, feet = [], [], [], 0
    for top in msp:
        for e, layer, _ in _iter_flat(top):
            t = e.dxftype()
            if t in ("LINE", "LWPOLYLINE", "POLYLINE") and is_wall(layer):
                if t == "LINE":
                    pts = [e.dxf.start, e.dxf.end]
                elif t == "LWPOLYLINE":
                    pts = [Point(x=q[0], y=q[1]) for q in e.get_points()]
                else:
                    pts = [v.dxf.location for v in e.vertices]
                xs += [q.x for q in pts]
                ys += [q.y for q in pts]
            elif t == "ARC" and 75 <= (e.dxf.end_angle - e.dxf.start_angle) % 360.0 <= 105:
                leaves.append(e.dxf.radius)
            elif t in ("TEXT", "MTEXT"):
                feet += bool(FEET_INCHES.search(e.plain_text()))
    if not xs:
        return scale
    size = max(max(xs) - min(xs), max(ys) - min(ys))
    leaves.sort()
    leaf = leaves[len(leaves) // 2] if leaves else None

    def fits(s, most):
        return 2.0 <= size * s <= most
    if fits(scale, 500.0):
        return scale
    order = (0.0254, 0.3048, 0.001, 0.01, 1.0) if feet >= 2 else (0.001, 1.0, 0.0254, 0.01, 0.3048)
    good = [s for s in order if fits(s, 150.0)]
    swing = [s for s in good if leaf and 0.45 <= leaf * s <= 1.35]
    return (swing or good or [scale])[0]


def list_layers(path: str) -> list[str]:
    return [l.dxf.name for l in ezdxf.readfile(path).layers]


def _bridged(segs, gap: float = DOOR_BRIDGE_M):
    """Extend both ends of each segment along its own direction by `gap`."""
    out = []
    for a, b in segs:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length == 0:
            continue
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        out.append(((a[0] - ux * gap, a[1] - uy * gap), (b[0] + ux * gap, b[1] + uy * gap)))
    return out


def _is_room_shaped(poly: Polygon) -> bool:
    """Reject wall cavities: long thin faces have a small minimum-rectangle side."""
    rect = poly.minimum_rotated_rectangle
    coords = list(rect.exterior.coords) if not rect.is_empty else []
    if len(coords) < 4:
        return False
    sides = [math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
             for i in range(len(coords) - 1)]
    return min(sides) >= MIN_ROOM_WIDTH_M


def _rooms_from_walls(segs, closers=()) -> list[Polygon]:
    """Faces of the wall network, minus wall cavities and slivers.

    `closers` are segments across known openings; they split rooms at doorways
    and windows of any width. Remaining short gaps are bridged by extending
    wall ends (DOOR_BRIDGE_M).
    """
    lines = unary_union([LineString(s) for s in _bridged(segs)]
                        + [LineString(s) for s in closers])
    faces = [
        poly for poly in polygonize(lines)
        if poly.area >= MIN_ROOM_AREA_M2 and _is_room_shaped(poly)
    ]
    # Polygonize returns the faces of a planar graph, so faces never overlap;
    # but a "room" that is the outline of the building can still contain wall
    # cavities as holes. Drop faces that contain another face (the footprint).
    return [
        face for face in faces
        if not any(other is not face and face.contains(other.representative_point())
                   and face.area > other.area * 1.5 for other in faces)
    ]


def _points_of(entity, scale: float) -> list[tuple[float, float]] | None:
    """Flattened (x, y) points of a curve-like entity, in metres."""
    try:
        path = ezpath.make_path(entity)
    except (TypeError, ValueError, AttributeError):
        return None
    try:
        pts = [(v.x * scale, v.y * scale) for v in path.flattening(0.01 / max(scale, 1e-9))]
    except Exception:  # noqa: BLE001 - malformed curves should not sink the parse
        return None
    return pts if len(pts) >= 2 else None


def _iter_flat(entity, layer_hint: str | None = None, depth: int = 0):
    """Yield (entity, effective_layer, block_names) with INSERTs expanded.

    Entities on layer "0" inside a block take the layer of the INSERT, as CAD does.
    """
    layer = entity.dxf.layer if entity.dxf.hasattr("layer") else "0"
    if layer == "0" and layer_hint:
        layer = layer_hint
    if entity.dxftype() == "INSERT" and depth < 8:
        try:
            children = list(entity.virtual_entities())
        except Exception:  # noqa: BLE001 - unsupported transforms: skip block
            return
        for child in children:
            for item, child_layer, names in _iter_flat(child, layer, depth + 1):
                yield item, child_layer, [entity.dxf.name, *names]
        return
    yield entity, layer, []


def parse_dxf(path: str, wall_layers=None, room_layers=None,
              units: str | None = None) -> NormalizedFloorplan:
    """Parse a DXF into metres.

    `units` (mm/cm/m/in/ft) overrides the file's $INSUNITS, for drawings whose
    header is missing or wrong — the usual cause of a room plan a thousand times
    too big or too small.
    """
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    warnings: list[str] = []

    if units:
        scale = UNITS_TO_M.get(units)
    else:
        code = doc.header.get("$INSUNITS", 0)
        scale = UNIT_TO_M.get(code)
        if scale is None and code not in (0, None):
            warnings.append(f"DXF unit code {code} is not supported; assumed millimetres. "
                            "Pass ?units=mm|cm|m|in|ft to override.")
    if scale is None:
        scale = 0.001
        if not warnings:
            warnings.append("DXF has no unit info; assumed millimetres. Verify scale.")

    if wall_layers:
        def is_wall(l): return l in wall_layers
    else:
        is_wall = wall_layer_test([l.dxf.name for l in doc.layers] + [
            e.dxf.layer for block in doc.blocks for e in block if e.dxf.hasattr("layer")])
    if not units:
        real = _true_scale(msp, scale, is_wall)
        if real != scale:
            warnings.append(f"The file says {UNIT_NAMES.get(scale, 'other units')}, but that gives a building of an "
                            f"impossible size; read as {UNIT_NAMES[real]}. Pass ?units=mm|cm|m|in|ft to override.")
            scale = real
    def is_room(l): return l in room_layers if room_layers else _is(l, ROOM_KEYS)

    segs: list[tuple] = []
    room_polys: list[Polygon] = []
    texts: list[Text] = []
    aux: list[list[tuple[float, float]]] = []        # linework on opening / lintel layers
    # Door/window elements: kind -> list of (key, list of polylines). Entities of
    # one INSERT share a key; loose entities are clustered afterwards.
    block_elements: dict[tuple, dict] = {}
    loose: dict[str, list[list[tuple[float, float]]]] = {"door": [], "window": []}
    arcs: list[tuple[list[tuple[float, float]], tuple[float, float], float]] = []

    for top_index, top in enumerate(msp):
        block_kind = None
        if top.dxftype() == "INSERT":
            block_kind = _opening_kind(top.dxf.name, top.dxf.layer)
        for e, layer, block_names in _iter_flat(top):
            t = e.dxftype()
            kind = block_kind or _opening_kind(layer, *block_names)

            if kind and t not in ("TEXT", "MTEXT", "HATCH", "INSERT", "ATTRIB"):
                pts = _points_of(e, scale)
                if pts:
                    if block_kind:
                        element = block_elements.setdefault(
                            (top_index,), {"kind": block_kind, "lines": [], "arcs": []})
                        element["lines"].append(pts)
                        if t == "ARC":
                            element["arcs"].append(
                                ((e.dxf.center.x * scale, e.dxf.center.y * scale), pts))
                    else:
                        loose[kind].append(pts)
                        if t == "ARC" and kind == "door":
                            arcs.append((pts, (e.dxf.center.x * scale, e.dxf.center.y * scale),
                                         e.dxf.radius * scale))
                continue

            if t == "LINE" and is_wall(layer):
                a, b = e.dxf.start, e.dxf.end
                segs.append(((a.x * scale, a.y * scale), (b.x * scale, b.y * scale)))
            elif t in ("LWPOLYLINE", "POLYLINE"):
                if t == "LWPOLYLINE":
                    pts = [(p[0], p[1]) for p in e.get_points()]
                else:
                    pts = [(v.dxf.location.x, v.dxf.location.y) for v in e.vertices]
                pts = [(x * scale, y * scale) for x, y in pts]
                if len(pts) < 2:
                    continue
                closed = e.closed if t == "LWPOLYLINE" else e.is_closed
                if is_room(layer) and closed and len(pts) >= 3:
                    room_polys.append(Polygon(pts))
                elif is_wall(layer):
                    ring = pts + ([pts[0]] if closed else [])
                    segs += list(zip(ring[:-1], ring[1:]))
            elif t == "ARC" and not is_wall(layer):
                # A bare quarter-circle of door radius is a door swing, whatever
                # layer it was drawn on.
                radius = e.dxf.radius * scale
                sweep = (e.dxf.end_angle - e.dxf.start_angle) % 360.0
                if DOOR_ARC_RADIUS_M[0] <= radius <= DOOR_ARC_RADIUS_M[1] and 60 <= sweep <= 120:
                    pts = _points_of(e, scale)
                    if pts:
                        arcs.append((pts, (e.dxf.center.x * scale, e.dxf.center.y * scale), radius))
                        loose["door"].append(pts)
            elif t in ("TEXT", "MTEXT"):
                txt = e.plain_text()
                if txt.strip():
                    texts.append(_middle(e, txt.strip(), scale))
            if _on_opening_layer(layer) and t in ("LINE", "LWPOLYLINE", "POLYLINE"):
                pts = _points_of(e, scale)
                if pts:
                    aux.append(pts)

    if not segs and not room_polys:
        raise ValueError(f"No walls or rooms found. Layers in file: {list_layers(path)}")

    # --- doors / windows -------------------------------------------------
    elements = list(block_elements.values())
    for kind, polylines in loose.items():
        for cluster in _cluster(polylines):
            element = {"kind": kind, "lines": cluster, "arcs": []}
            for pts, centre, _radius in arcs:
                if any(pts is line for line in cluster):
                    element["arcs"].append((centre, pts))
            elements.append(element)

    solid = read_solid(segs, aux, elements, texts, codes=scale in (0.0254, 0.3048), known=room_polys)
    if solid is not None:
        solid, elements = solid
        walls = _solid_walls(solid)
        openings = [_opening(g.kind, g.a, g.b, walls, g.sure) for g in solid.gaps]
        placed = len(openings)
        for element in elements:                 # drawn over a wall that runs on under it
            segment = _element_axis(element, segs)
            if segment and LineString(segment).distance(solid.walls) < 0.3 and not any(
                    _duplicates(openings[:placed], k, *segment) for k in ("door", "window")) \
                    and not _duplicates(openings, element["kind"], *segment):
                openings.append(_opening(element["kind"], *segment, walls, 0.8))
        unexplained = sum(1 for g in solid.gaps if g.sure == 0.5)
        warnings.append(f"Double-line walls: {len(walls)} walls with measured thickness.")
    else:
        paired = _pair_wall_faces(segs)
        if paired is not None:
            centrelines, leftovers = paired
            walls = [Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1]),
                          thickness_m=round(t, 3)) for a, b, t in centrelines]
            walls += [Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1])) for a, b in leftovers]
            warnings.append(
                f"Double-line walls: {len(centrelines)} wall centre lines with measured "
                "thickness built from paired face lines."
            )
        else:
            walls = [Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1])) for a, b in segs]

        openings, unexplained = _place_openings(elements, segs, walls)
    if unexplained:
        warnings.append(
            f"{unexplained} wall gap(s) with no door/window entity were treated as "
            "doors (confidence 0.5)."
        )

    # --- rooms -----------------------------------------------------------
    inferred = False
    if not room_polys and segs:
        closers = [((o.start.x, o.start.y), (o.end.x, o.end.y)) for o in openings]
        room_polys = solid.rooms if solid is not None else _rooms_from_walls(segs, closers)
        inferred = True
        warnings.append(
            "No rooms layer; rooms inferred from wall loops "
            "(doors/windows closed; other gaps up to 0.9 m bridged; may be inaccurate)."
        )

    rooms = []
    for i, poly in enumerate(room_polys):
        label = room_name([t for t in texts if poly.contains(SPoint(*t.at))])
        rooms.append(Room(
            id=f"room_{i}", label=label, label_source="drawing" if label else None,
            area_m2=round(poly.area, 3), inferred=inferred,
            polygon=[Point(x=x, y=y) for x, y in poly.exterior.coords[:-1]],
        ))

    if solid is not None:
        x0, y0, x1, y1 = solid.walls.bounds
        edge = [((x0, y0), (x1, y1))]
    else:
        edge = segs
    xs = [p[0] for s in edge for p in s] + [pt.x for r in rooms for pt in r.polygon]
    ys = [p[1] for s in edge for p in s] + [pt.y for r in rooms for pt in r.polygon]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    if max(width, height) < 2.0 or max(width, height) > 500.0:
        warnings.append(
            f"Plan footprint is {width:.1f} x {height:.1f} m, which looks wrong for a "
            "building. Check the drawing units and retry the upload with "
            "?units=mm|cm|m|in|ft."
        )
    doors = sum(1 for o in openings if o.kind == "door")
    warnings.append(f"Openings: {doors} doors, {len(openings) - doors} windows.")
    return NormalizedFloorplan(
        source_format="dxf", bounds=(min(xs), min(ys), max(xs), max(ys)),
        walls=walls, rooms=rooms, openings=openings, warnings=warnings,
    )


def _middle(e, value: str, scale: float) -> Text:
    """A text with roughly the middle of its first line (its insertion point is often its left end)."""
    height = (e.dxf.height if e.dxftype() == "TEXT" else e.dxf.char_height) * scale
    at, left = e.dxf.insert, True
    if e.dxftype() == "TEXT":
        if (e.dxf.get("halign", 0) or e.dxf.get("valign", 0)) and e.dxf.hasattr("align_point"):
            at, left = e.dxf.align_point, e.dxf.get("halign", 0) == 0
    else:
        left = e.dxf.get("attachment_point", 1) in (1, 4, 7)
    half = 0.4 * height * len(value.splitlines()[0]) if left else 0.0
    turn = math.radians(e.dxf.get("rotation", 0.0))
    put = e.dxf.insert
    return Text(value, at.x * scale + half * math.cos(turn), at.y * scale + half * math.sin(turn), height,
                (put.x * scale, put.y * scale))


def _solid_walls(solid) -> list[Wall]:
    """Centre lines with thickness from the outline of the wall material."""
    edges = []
    for part in getattr(solid.walls, "geoms", [solid.walls]):
        for ring in (part.exterior, *part.interiors):
            pts = list(ring.coords)
            edges += list(zip(pts[:-1], pts[1:]))
    centrelines, _ = _pair_wall_faces(edges, solid.walls, solid.thickest) or ([], [])
    strip = {k: LineString([a, b]).buffer(t / 2, cap_style=2) for k, (a, b, t) in enumerate(centrelines)}
    long = unary_union([strip[k] for k, (a, b, t) in enumerate(centrelines) if math.dist(a, b) >= t]).buffer(0.005)
    centrelines = [c for k, c in enumerate(centrelines)          # a wall's end read crosswise adds nothing
                   if math.dist(c[0], c[1]) >= c[2] or strip[k].difference(long).area > 0.1 * strip[k].area]
    walls = [Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1]), thickness_m=round(t, 3))
             for a, b, t in centrelines]
    return walls + [Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1])) for a, b in solid.lines]


def _join_collinear(segs, tol: float = 1e-4):
    """Join collinear segments that touch or overlap (CAD often splits one face
    line at every vertex of the outline it was drawn from)."""
    groups: dict[tuple, list] = {}
    for a, b in segs:
        length = math.dist(a, b)
        if length < 1e-9:
            continue
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        if ux < -1e-12 or (abs(ux) <= 1e-12 and uy < 0):
            ux, uy = -ux, -uy
        offset = a[0] * -uy + a[1] * ux
        key = (round(ux, 4), round(uy, 4), round(offset, 3))
        t0 = a[0] * ux + a[1] * uy
        t1 = b[0] * ux + b[1] * uy
        groups.setdefault(key, []).append((min(t0, t1), max(t0, t1), ux, uy, offset))
    out = []
    for items in groups.values():
        items.sort()
        lo, hi, ux, uy, offset = items[0]
        for t0, t1, *_ in items[1:]:
            if t0 <= hi + tol:
                hi = max(hi, t1)
                continue
            out.append(((ux * lo - uy * offset, uy * lo + ux * offset),
                        (ux * hi - uy * offset, uy * hi + ux * offset)))
            lo, hi = t0, t1
        out.append(((ux * lo - uy * offset, uy * lo + ux * offset),
                    (ux * hi - uy * offset, uy * hi + ux * offset)))
    return out


MAX_WALL_THICKNESS_M = 0.45   # thicker "walls" are more likely a closet or shaft
MIN_PAIRED_SHARE = 0.3        # below this share of paired lines, the plan is single-line


def _pair_wall_faces(segs, material=None, most: float = MAX_WALL_THICKNESS_M):
    """Double-line walls -> centre lines with thickness.

    CAD plans usually draw both faces of a wall. Extruding each face line as a
    wall doubles the thickness and leaves stubs in openings, so parallel face
    lines that bound a thin cavity (a polygonized face narrower than
    MAX_WALL_THICKNESS_M) become one centre line over the extent of both faces.
    Returns None for single-line drawings. Openings and rooms keep using the
    face lines (their gaps and loops are what the drawing really shows).
    """
    if len(segs) < 4:
        return None
    total = len(segs)
    if material is not None:
        segs, cavity = _join_collinear(segs), material.buffer(1e-6)
    else:
        lines = [LineString(s) for s in segs if math.dist(*s) > 1e-9]
        faces = list(polygonize(unary_union(lines)))
        segs = _join_collinear(segs)
        cavities = [f for f in faces if f.length > 0 and 2.0 * f.area / f.length <= MAX_WALL_THICKNESS_M]
        if not cavities:
            return None
        cavity = unary_union(cavities).buffer(1e-6)

    raw: list[tuple] = []
    used = [False] * len(segs)
    for i, (a, b) in enumerate(segs):
        li = math.dist(a, b)
        if li < 1e-9:
            continue
        ux, uy = (b[0] - a[0]) / li, (b[1] - a[1]) / li
        nx, ny = -uy, ux
        for j in range(i + 1, len(segs)):
            c, d = segs[j]
            lj = math.dist(c, d)
            if lj < 1e-9 or abs(((d[0] - c[0]) * ux + (d[1] - c[1]) * uy) / lj) < 0.999:
                continue
            oc = (c[0] - a[0]) * nx + (c[1] - a[1]) * ny
            od = (d[0] - a[0]) * nx + (d[1] - a[1]) * ny
            if abs(oc - od) > 0.01 or not (0.04 <= abs(oc) <= most):
                continue
            pc = (c[0] - a[0]) * ux + (c[1] - a[1]) * uy
            pd = (d[0] - a[0]) * ux + (d[1] - a[1]) * uy
            lo_j, hi_j = min(pc, pd), max(pc, pd)
            overlap_lo, overlap_hi = max(0.0, lo_j), min(li, hi_j)
            if overlap_hi - overlap_lo < 0.02:
                continue
            mid = (overlap_lo + overlap_hi) / 2.0
            off = oc / 2.0
            probe = SPoint(a[0] + ux * mid + nx * off, a[1] + uy * mid + ny * off)
            if not cavity.contains(probe):
                continue
            lo, hi = min(0.0, lo_j), max(li, hi_j)
            if material is not None:             # wall all the way between the two faces, not two walls
                def solid_between(t0, t1):
                    p, q = ((a[0] + ux * t, a[1] + uy * t) for t in (t0, t1))
                    strip = Polygon([p, q, (q[0] + nx * oc, q[1] + ny * oc), (p[0] + nx * oc, p[1] + ny * oc)])
                    return strip.intersection(cavity).area >= 0.9 * strip.area
                if not solid_between(overlap_lo, overlap_hi):
                    continue
                if not solid_between(lo, hi):    # a jamb facing a long outer face: only as far as both go
                    lo, hi = overlap_lo, overlap_hi
            raw.append(((a[0] + nx * off, a[1] + ny * off), (ux, uy), lo, hi, abs(oc)))
            used[i] = used[j] = True

    if material is None and (sum(used) < MIN_PAIRED_SHARE * len(segs) or total < 4):
        return None

    # Merge collinear overlapping centre lines (one face paired with several).
    merged: list[list] = []
    for origin, (ux, uy), lo, hi, t in raw:
        nx, ny = -uy, ux
        for m in merged:
            mo, (mx_, my_), mlo, mhi, mt = m
            if abs(ux * mx_ + uy * my_) < 0.999 or abs(t - mt) > 0.02:
                continue
            if abs((origin[0] - mo[0]) * (-my_) + (origin[1] - mo[1]) * mx_) > 0.01:
                continue
            shift = (origin[0] - mo[0]) * mx_ + (origin[1] - mo[1]) * my_
            sign = 1.0 if ux * mx_ + uy * my_ > 0 else -1.0
            a_, b_ = sorted((shift + sign * lo, shift + sign * hi))
            if a_ > mhi + 1e-6 or b_ < mlo - 1e-6:
                continue
            m[2], m[3] = min(mlo, a_), max(mhi, b_)
            break
        else:
            merged.append([origin, (ux, uy), lo, hi, t])

    centrelines = [
        ((o[0] + ux * lo, o[1] + uy * lo), (o[0] + ux * hi, o[1] + uy * hi), t)
        for o, (ux, uy), lo, hi, t in merged
    ]
    # Unpaired lines: drop jamb/end caps (short lines on a cavity edge), keep the rest.
    edge = cavity.boundary.buffer(0.01)
    leftovers = [
        s for k, s in enumerate(segs)
        if not used[k] and not (math.dist(*s) <= MAX_WALL_THICKNESS_M + 0.01
                                and edge.contains(LineString(s)))
    ]
    return centrelines, leftovers


def _cluster(polylines: list[list[tuple[float, float]]]) -> list[list[list[tuple[float, float]]]]:
    """Group loose door/window entities that touch (leaf + arc, window panes)."""
    if not polylines:
        return []
    shapes = [LineString(p).buffer(ELEMENT_CLUSTER_M) for p in polylines]
    parent = list(range(len(shapes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            if find(i) != find(j) and shapes[i].intersects(shapes[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i, pts in enumerate(polylines):
        groups.setdefault(find(i), []).append(pts)
    return list(groups.values())


def _place_openings(elements, segs, walls) -> tuple[list[Opening], int]:
    """Put each door/window element into the wall gap it occupies."""
    gaps = find_wall_gaps(segs, MIN_GAP_M, MAX_GAP_M)
    taken = [False] * len(gaps)
    openings: list[Opening] = []

    for element in elements:
        geometry = MultiLineString(element["lines"])
        # A swing arc's hull misses its hinge (the arc centre), and the hinge is
        # where the gap starts: include it.
        hinges = [SPoint(centre) for centre, _ in element["arcs"]]
        geometry = unary_union([geometry, *hinges]) if hinges else geometry
        hull = geometry.convex_hull.buffer(0.15)
        centre = geometry.convex_hull.centroid
        best, best_d = None, math.inf
        for index, gap in enumerate(gaps):
            if taken[index]:
                continue
            mid = SPoint(*gap.midpoint)
            if not hull.contains(mid):
                continue
            d = mid.distance(centre)
            if d < best_d:
                best, best_d = index, d

        if best is not None:
            taken[best] = True
            start, end = gaps[best].start, gaps[best].end
            confidence = 1.0
        else:
            # Wall drawn straight through (common for windows): use the element.
            segment = _element_axis(element, segs)
            if segment is None:
                continue
            start, end = segment
            confidence = 0.8
            if _duplicates(openings, element["kind"], start, end):
                continue
        openings.append(_opening(element["kind"], start, end, walls, confidence))

    unexplained = 0
    for index, gap in enumerate(gaps):
        if taken[index] or not (UNEXPLAINED_GAP_M[0] <= gap.width <= UNEXPLAINED_GAP_M[1]):
            continue
        if _duplicates(openings, "door", gap.start, gap.end) or \
                _duplicates(openings, "window", gap.start, gap.end):
            continue
        openings.append(_opening("door", gap.start, gap.end, walls, 0.5))
        unexplained += 1
    return openings, unexplained


def _duplicates(openings, kind, start, end) -> bool:
    mx, my = (start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0
    for o in openings:
        if o.kind != kind:
            continue
        ox, oy = (o.start.x + o.end.x) / 2.0, (o.start.y + o.end.y) / 2.0
        if math.hypot(mx - ox, my - oy) < DUPLICATE_M:
            return True
    return False


def _element_axis(element, segs):
    """Opening segment from the element alone (no wall gap found).

    Door with a swing arc: hinge = arc centre, the opening runs to whichever arc
    end lies along a wall. Anything else: long axis of its bounding rectangle.
    """
    wall_lines = MultiLineString([list(s) for s in segs]) if segs else None
    for centre, pts in element["arcs"]:
        ends = [pts[0], pts[-1]]
        if wall_lines is not None:
            ends.sort(key=lambda p: LineString([centre, p]).centroid.distance(wall_lines))
        return centre, ends[0]

    rect = MultiLineString(element["lines"]).minimum_rotated_rectangle
    if rect.geom_type == "LineString":  # all parts collinear
        coords = list(rect.coords)
        return coords[0], coords[-1]
    if rect.geom_type != "Polygon":
        return None
    c = list(rect.exterior.coords)
    sides = [(c[0], c[1]), (c[1], c[2])]
    a, b = max(sides, key=lambda side: math.dist(*side))
    if math.dist(a, b) < 0.2:
        return None
    # Long axis, shifted onto the rectangle's centre line.
    cx, cy = rect.centroid.x, rect.centroid.y
    hx, hy = (b[0] - a[0]) / 2.0, (b[1] - a[1]) / 2.0
    return (cx - hx, cy - hy), (cx + hx, cy + hy)


def _opening(kind, start, end, walls, confidence) -> Opening:
    width = math.hypot(end[0] - start[0], end[1] - start[1])
    return Opening(
        kind=kind,
        start=Point(x=start[0], y=start[1]), end=Point(x=end[0], y=end[1]),
        width_m=round(width, 3),
        wall_index=nearest_wall_index(walls, start, end, WALL_MATCH_M),
        confidence=confidence,
    )
