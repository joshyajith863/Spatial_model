"""DXF -> NormalizedFloorplan (vector input only)."""
import math

import ezdxf
from shapely.geometry import LineString, Point as SPoint, Polygon
from shapely.ops import polygonize, unary_union

from app.models import NormalizedFloorplan, Point, Room, Wall

# ezdxf $INSUNITS code -> metres per unit
UNIT_TO_M = {0: None, 1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
UNITS_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}
WALL_KEYS = ("wall",)
ROOM_KEYS = ("room", "space", "area")

# Door openings are gaps in the wall linework, so a plain polygonize leaves every
# room open. Extending each wall end by half a typical door closes those gaps
# (0.9 m door) without needing door layers.
DOOR_BRIDGE_M = 0.45
MIN_ROOM_AREA_M2 = 1.0
# Wall cavities (between the two lines of a double-line wall) are long, thin faces
# that can exceed the area filter; rooms are wider than this.
MIN_ROOM_WIDTH_M = 0.4


def _is(layer: str, keys) -> bool:
    return any(k in layer.lower() for k in keys)


def list_layers(path: str) -> list[str]:
    return [l.dxf.name for l in ezdxf.readfile(path).layers]


def _bridged(segs, gap: float = DOOR_BRIDGE_M):
    """Extend both ends of each segment along its own direction by `gap`.

    The extension is capped at half the segment length so short chords (a DXF arc
    flattened into segments) don't overshoot and cut new faces.
    """
    out = []
    for a, b in segs:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length == 0:
            continue
        extension = min(gap, length * 0.49)
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        out.append(((a[0] - ux * extension, a[1] - uy * extension),
                    (b[0] + ux * extension, b[1] + uy * extension)))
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


def _rooms_from_walls(segs) -> list[Polygon]:
    """Faces of the (gap-bridged) wall network, minus wall cavities and slivers."""
    lines = unary_union([LineString(s) for s in _bridged(segs)])
    return [
        poly for poly in polygonize(lines)
        if poly.area >= MIN_ROOM_AREA_M2 and _is_room_shaped(poly)
    ]


ARC_SEGMENTS = 12
MAX_INSERT_DEPTH = 3


def _iter_entities(container, depth: int = 0):
    """Yield entities, expanding INSERT blocks (real plans hide walls in blocks)."""
    for entity in container:
        if entity.dxftype() == "INSERT" and depth < MAX_INSERT_DEPTH:
            try:
                children = list(entity.virtual_entities())
            except Exception:  # noqa: BLE001 - missing block definition: skip it
                continue
            yield from _iter_entities(children, depth + 1)
        else:
            yield entity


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

    scale = UNITS_TO_M.get(units) if units else UNIT_TO_M.get(doc.header.get("$INSUNITS", 0))
    if scale is None:
        scale = 0.001
        warnings.append("DXF has no unit info; assumed millimetres. Verify scale.")

    def is_wall(l): return l in wall_layers if wall_layers else _is(l, WALL_KEYS)
    def is_room(l): return l in room_layers if room_layers else _is(l, ROOM_KEYS)

    segs: list[tuple] = []
    room_polys: list[Polygon] = []
    texts: list[tuple[str, float, float]] = []

    for e in _iter_entities(msp):
        layer, t = e.dxf.layer, e.dxftype()
        if t == "LINE" and is_wall(layer):
            a, b = e.dxf.start, e.dxf.end
            segs.append(((a.x * scale, a.y * scale), (b.x * scale, b.y * scale)))
        elif t == "ARC" and is_wall(layer):
            cx, cy, radius = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
            start = math.radians(e.dxf.start_angle)
            end = math.radians(e.dxf.end_angle)
            if end <= start:
                end += 2 * math.pi
            pts = [
                ((cx + radius * math.cos(start + (end - start) * i / ARC_SEGMENTS)) * scale,
                 (cy + radius * math.sin(start + (end - start) * i / ARC_SEGMENTS)) * scale)
                for i in range(ARC_SEGMENTS + 1)
            ]
            segs += list(zip(pts[:-1], pts[1:]))
        elif t in ("LWPOLYLINE", "POLYLINE"):
            pts = ([(p[0], p[1]) for p in e.get_points()] if t == "LWPOLYLINE"
                   else [(v.dxf.location.x, v.dxf.location.y) for v in e.vertices])
            pts = [(x * scale, y * scale) for x, y in pts]
            if len(pts) < 2:
                continue
            closed = e.closed
            if is_room(layer) and closed and len(pts) >= 3:
                room_polys.append(Polygon(pts))
            elif is_wall(layer):
                ring = pts + ([pts[0]] if closed else [])
                segs += list(zip(ring[:-1], ring[1:]))
        elif t in ("TEXT", "MTEXT"):
            txt = e.dxf.text if t == "TEXT" else e.plain_text()
            ins = e.dxf.insert
            if txt.strip():
                texts.append((txt.strip(), ins.x * scale, ins.y * scale))

    if not segs and not room_polys:
        raise ValueError(f"No walls or rooms found. Layers in file: {list_layers(path)}")

    inferred = False
    if not room_polys and segs:
        room_polys = _rooms_from_walls(segs)
        inferred = True
        warnings.append(
            "No rooms layer; rooms inferred from wall loops "
            "(gaps up to 0.9 m bridged as doors; may be inaccurate)."
        )

    rooms = []
    for i, poly in enumerate(room_polys):
        label = next((t for t, x, y in texts if poly.contains(SPoint(x, y))), None)
        rooms.append(Room(
            id=f"room_{i}", label=label, area_m2=round(poly.area, 3), inferred=inferred,
            polygon=[Point(x=x, y=y) for x, y in poly.exterior.coords[:-1]],
        ))

    xs = [p[0] for s in segs for p in s] + [x for r in rooms for pt in r.polygon for x in (pt.x,)]
    ys = [p[1] for s in segs for p in s] + [y for r in rooms for pt in r.polygon for y in (pt.y,)]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    if max(width, height) < 2.0 or max(width, height) > 500.0:
        warnings.append(
            f"Plan footprint is {width:.1f} x {height:.1f} m, which looks wrong for a "
            "building. Check the drawing units and retry the upload with "
            "?units=mm|cm|m|in|ft."
        )
    return NormalizedFloorplan(
        source_format="dxf", bounds=(min(xs), min(ys), max(xs), max(ys)),
        walls=[Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1])) for a, b in segs],
        rooms=rooms, warnings=warnings,
    )
