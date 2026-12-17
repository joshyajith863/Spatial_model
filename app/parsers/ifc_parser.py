"""IFC (BIM) -> one NormalizedFloorplan per storey.

An IFC file is a whole building: storeys with heights, walls, doors and
windows with real sill/head heights, named spaces and stair flights. This
module cuts each storey the way an architect's plan is drawn, with a horizontal
section 1.2 m above the floor, and reads the rest from the model:

* walls: the section through every wall that crosses the cut height. Each
  piece between openings becomes a wall centre line with its measured thickness;
* doors / windows: the void each one fills (IfcOpeningElement, else the
  element itself), giving width, position, sill and head;
* rooms: IfcSpace footprints, named from LongName/Name ("Living Room");
* stairs: IfcStairFlight footprints, with riser count when the file has it.

Storeys with no door (foundations, roof storeys) are skipped. The site's
latitude and the model's true north come along when the file has them.

ifcopenshell is optional (``pip install ifcopenshell``): without it,
`ifc_available()` is False and the API answers 503 for IFC uploads.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import MultiPoint, Point as SPoint, Polygon
from shapely.ops import polygonize, unary_union

from app.models import NormalizedFloorplan, Opening, Point, Room, Stair, Wall
from app.parsers.openings import nearest_wall_index

CUT_HEIGHT_M = 1.2          # plan cut above the storey's floor
SNAP_M = 1e-4               # section endpoints are rounded to this before joining
MIN_WALL_PIECE_M = 0.05
WALL_MATCH_M = 0.6
DEFAULT_TOP_STOREY_M = 3.0


def ifc_available() -> bool:
    try:
        import ifcopenshell  # noqa: F401
        import ifcopenshell.geom  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means "not available"
        return False
    return True


@dataclass
class IfcStorey:
    name: str
    elevation_m: float
    height_m: float
    floorplan: NormalizedFloorplan


@dataclass
class IfcBuilding:
    name: str
    storeys: list[IfcStorey]
    latitude: float | None = None
    north_offset_deg: float | None = None
    warnings: list[str] = field(default_factory=list)


def _settings():
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    return settings


class _Meshes:
    """Triangulated geometry per element, in metres, computed once."""

    def __init__(self, model, scale: float):
        self.settings = _settings()
        self.scale = scale
        self.cache: dict[int, tuple[np.ndarray, np.ndarray] | None] = {}
        self.model = model

    def get(self, element):
        key = element.id()
        if key not in self.cache:
            import ifcopenshell.geom

            try:
                shape = ifcopenshell.geom.create_shape(self.settings, element)
                verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
                faces = np.array(shape.geometry.faces, dtype=int).reshape(-1, 3)
                self.cache[key] = (verts, faces) if len(faces) else None
            except Exception:  # noqa: BLE001 - elements without a body are skipped
                self.cache[key] = None
        return self.cache[key]


def _section(verts: np.ndarray, faces: np.ndarray, z: float) -> list[tuple]:
    """Segments where the plane at height z cuts the triangles."""
    segments = []
    tri = verts[faces]                      # (n, 3, 3)
    d = tri[:, :, 2] - z
    crossing = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    for t, dist in zip(tri[crossing], d[crossing]):
        points = []
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            da, db = dist[i], dist[(i + 1) % 3]
            if (da < 0) != (db < 0):
                s = da / (da - db)
                p = a + (b - a) * s
                points.append((round(p[0] / SNAP_M) * SNAP_M, round(p[1] / SNAP_M) * SNAP_M))
        if len(points) == 2 and points[0] != points[1]:
            segments.append((points[0], points[1]))
    return segments


def _footprint(verts: np.ndarray, faces: np.ndarray):
    """Union of the triangles seen from above (exact for prismatic elements)."""
    tris = [Polygon(t[:, :2]) for t in verts[faces]]
    parts = [t.buffer(1e-4) for t in tris if t.is_valid and t.area > 1e-7]
    if not parts:
        return None
    shape = unary_union(parts).buffer(-1e-4)
    if shape.is_empty:
        return None
    return max(getattr(shape, "geoms", [shape]), key=lambda g: g.area)


def _axis(poly) -> tuple[tuple, tuple, float, float] | None:
    """(start, end, width across, length along) of a polygon's minimum rectangle."""
    rect = poly.minimum_rotated_rectangle
    if rect.is_empty or not hasattr(rect, "exterior"):
        return None
    c = np.array(rect.exterior.coords[:4])
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    if l1 >= l2:
        a, b = (c[0] + c[3]) / 2, (c[1] + c[2]) / 2
        return tuple(a), tuple(b), l2, l1
    a, b = (c[0] + c[1]) / 2, (c[3] + c[2]) / 2
    return tuple(a), tuple(b), l1, l2


def _along(poly, whole):
    """A wall piece as (start, end, thickness, length) along its wall's axis."""
    if whole is None:
        return _axis(poly)
    a, b, _w, length = whole
    if length < 1e-6:
        return _axis(poly)
    u = np.array([b[0] - a[0], b[1] - a[1]]) / length
    n = np.array([-u[1], u[0]])
    pts = np.array(poly.exterior.coords)
    t = pts @ u
    d = pts @ n
    mid_d = (d.min() + d.max()) / 2
    start = u * t.min() + n * mid_d
    end = u * t.max() + n * mid_d
    return tuple(start), tuple(end), float(d.max() - d.min()), float(t.max() - t.min())


FIXED_WORDS = ("fixed", "fix ", "picture", "curtain", "glazing", "skylight")
HINGED_WORDS = ("casement", "awning", "hopper", "pivot", "tilt", "turn", "hinged", "single", "double")


def _openable(element) -> float | None:
    """Share of a window that opens, from its type or name; None when unknown."""
    words = " ".join(str(v) for v in (
        getattr(element, "Name", None), getattr(element, "ObjectType", None),
        getattr(element, "PredefinedType", None), getattr(element, "PartitioningType", None),
    ) if v).lower()
    for rel in getattr(element, "IsTypedBy", None) or getattr(element, "IsDefinedBy", None) or []:
        kind = getattr(rel, "RelatingType", None)
        if kind is not None:
            words += " " + " ".join(str(v) for v in (kind.Name, getattr(kind, "PartitioningType", None)) if v).lower()
    if any(w in words for w in FIXED_WORDS):
        return 0.0
    if "slid" in words:
        return 0.5
    if any(w in words for w in HINGED_WORDS):
        return 0.9
    return None


def _merge_stacked(openings: list[Opening]) -> list[Opening]:
    """Windows stacked one above another in the same void become one opening."""
    out: list[Opening] = []
    for o in openings:
        mid = ((o.start.x + o.end.x) / 2, (o.start.y + o.end.y) / 2)
        twin = next((k for k in out if k.kind == o.kind == "window"
                     and abs(k.width_m - o.width_m) < 0.05
                     and math.hypot((k.start.x + k.end.x) / 2 - mid[0],
                                    (k.start.y + k.end.y) / 2 - mid[1]) < 0.05), None)
        if twin is None:
            out.append(o)
            continue
        h_twin = (twin.head_m or 0.0) - (twin.sill_m or 0.0)
        h_new = (o.head_m or 0.0) - (o.sill_m or 0.0)
        if twin.openable is not None or o.openable is not None:
            f_twin = twin.openable if twin.openable is not None else 0.5
            f_new = o.openable if o.openable is not None else 0.5
            twin.openable = round((f_twin * h_twin + f_new * h_new) / max(h_twin + h_new, 1e-6), 3)
        twin.sill_m = min(twin.sill_m or 0.0, o.sill_m or 0.0)
        twin.head_m = max(twin.head_m or 0.0, o.head_m or 0.0)
    return out


def _unit_scale(model) -> float:
    """Metres per model length unit (IFC files are often in millimetres)."""
    try:
        import ifcopenshell.util.unit as unit

        return float(unit.calculate_unit_scale(model))
    except Exception:  # noqa: BLE001
        return 1.0


def _site_latitude(model) -> float | None:
    for site in model.by_type("IfcSite"):
        lat = getattr(site, "RefLatitude", None)
        if lat:
            parts = list(lat) + [0, 0, 0]
            sign = -1 if any(p < 0 for p in parts[:3]) else 1
            value = abs(parts[0]) + abs(parts[1]) / 60 + abs(parts[2]) / 3600
            if 0 < value <= 90:
                return round(sign * value, 4)
    return None


def _true_north(model) -> float | None:
    """Clockwise degrees from plan +y to true north (the API's north offset)."""
    for context in model.by_type("IfcGeometricRepresentationContext"):
        north = getattr(context, "TrueNorth", None)
        if north is not None and north.DirectionRatios:
            x, y = north.DirectionRatios[:2]
            if abs(x) > 1e-9 or abs(y) > 1e-9:
                # TrueNorth is the plan direction that points north; the offset
                # that turns plan +y onto it is measured the other way round.
                return round((-math.degrees(math.atan2(x, y))) % 360.0, 2)
            return 0.0
    return None


def _decomposed(storey) -> list:
    import ifcopenshell.util.element as util

    return list(util.get_decomposition(storey))


def parse_ifc(path: str) -> IfcBuilding:
    import ifcopenshell

    model = ifcopenshell.open(path)
    scale = _unit_scale(model)
    meshes = _Meshes(model, scale)
    warnings: list[str] = []

    storeys = sorted(model.by_type("IfcBuildingStorey"), key=lambda s: s.Elevation or 0.0)
    if not storeys:
        raise ValueError("The IFC file has no building storeys.")

    candidates = [e for kind in ("IfcWall", "IfcDoor", "IfcWindow", "IfcStairFlight")
                  for e in model.by_type(kind)]

    def z_range(element):
        geometry = meshes.get(element)
        if geometry is None:
            return None
        verts = geometry[0]
        return float(verts[:, 2].min()), float(verts[:, 2].max())

    kept: list[IfcStorey] = []
    elevations = [(s.Elevation or 0.0) * scale for s in storeys]
    for index, storey in enumerate(storeys):
        own = _decomposed(storey)
        name = storey.LongName or storey.Name or f"Storey {index + 1}"
        floor = elevations[index]
        above = next((e for e in elevations[index + 1:] if e > floor + 1.5), None)
        if not any(e.is_a("IfcDoor") for e in own) and not any(
                e.is_a("IfcDoor") and _crosses(z_range(e), floor + CUT_HEIGHT_M) for e in candidates):
            warnings.append(f"Skipped storey '{name}': no doors (foundation or roof).")
            continue
        cut = floor + CUT_HEIGHT_M
        try:
            floorplan = _storey_plan(own, candidates, meshes, z_range, floor, cut, above)
        except ValueError as exc:
            warnings.append(f"Skipped storey '{name}': {exc}")
            continue
        height = (above - floor) if above is not None else DEFAULT_TOP_STOREY_M
        kept.append(IfcStorey(name=name, elevation_m=round(floor, 3),
                              height_m=round(height, 3), floorplan=floorplan))

    if not kept:
        raise ValueError("No storey with walls and doors was found in the IFC file.")

    base = kept[0].elevation_m
    for storey in kept:
        storey.elevation_m = round(storey.elevation_m - base, 3)

    buildings = model.by_type("IfcBuilding")
    title = (buildings[0].LongName or buildings[0].Name) if buildings else None
    project = model.by_type("IfcProject")
    title = title or (project[0].LongName or project[0].Name if project else None) or "Building"
    return IfcBuilding(name=str(title), storeys=kept, latitude=_site_latitude(model),
                       north_offset_deg=_true_north(model), warnings=warnings)


def _crosses(span, z) -> bool:
    return span is not None and span[0] <= z <= span[1]


def _storey_plan(own, candidates, meshes, z_range, floor, cut, above) -> NormalizedFloorplan:
    top = above if above is not None else floor + 1e9
    walls: list[Wall] = []
    for element in candidates:
        if not element.is_a("IfcWall") or not _crosses(z_range(element), cut):
            continue
        verts, faces = meshes.get(element)
        # The wall's own direction: a pier between two windows is shorter
        # along the wall than it is thick, so its piece alone would point the
        # wrong way.
        whole = _axis(MultiPoint(verts[:, :2]).convex_hull)
        segments = _section(verts, faces, cut)
        for poly in polygonize(segments):
            piece = _along(poly, whole)
            if piece is None:
                continue
            a, b, thickness, length = piece
            if length < MIN_WALL_PIECE_M or thickness <= 0:
                continue
            walls.append(Wall(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1]),
                              thickness_m=round(thickness, 3)))
    if not walls:
        raise ValueError("no walls cross the plan cut")

    rooms: list[Room] = []
    spaces = [e for e in own if e.is_a("IfcSpace")]
    for i, space in enumerate(spaces):
        geometry = meshes.get(space)
        if geometry is None:
            continue
        poly = _footprint(*geometry)
        if poly is None or poly.area < 0.5:
            continue
        poly = poly.simplify(0.01)
        label = (space.LongName or space.Name or "").strip() or None
        rooms.append(Room(
            id=f"room_{len(rooms)}", label=label, label_source="drawing" if label else None,
            label_confidence=1.0 if label else None, area_m2=round(poly.area, 3),
            polygon=[Point(x=x, y=y) for x, y in list(poly.exterior.coords)[:-1]],
        ))

    openings: list[Opening] = []
    for element in candidates:
        if not (element.is_a("IfcDoor") or element.is_a("IfcWindow")):
            continue
        span = z_range(element)
        if span is None or not (span[0] < floor + 2.4 and span[1] > floor + 0.3) \
                or span[0] < floor - 0.3 or span[0] >= top - 0.1:
            continue
        void = _void_of(element)
        geometry = meshes.get(void) if void is not None else None
        geometry = geometry or meshes.get(element)
        poly = _footprint(*geometry)
        if poly is None:
            continue
        axis = _axis(poly)
        if axis is None:
            continue
        a, b, _depth, length = axis
        width = getattr(element, "OverallWidth", None)
        width = float(width) * meshes.scale if width else length
        if abs(width - length) > 0.3:  # the void's own length is more reliable
            width = length
        kind = "door" if element.is_a("IfcDoor") else "window"
        index = nearest_wall_index(walls, a, b, WALL_MATCH_M)
        openable = _openable(element) if kind == "window" else None
        openings.append(Opening(
            kind=kind, start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1]),
            width_m=round(width, 3), wall_index=index, confidence=1.0, verified=True,
            sill_m=round(max(0.0, span[0] - floor), 3) if kind == "window" else 0.0,
            head_m=round(span[1] - floor, 3), openable=openable,
        ))

    openings = _merge_stacked(openings)

    stairs: list[Stair] = []
    for element in candidates:
        if not element.is_a("IfcStairFlight"):
            continue
        span = z_range(element)
        if span is None or not (floor - 0.1 <= span[0] < top - 0.1):
            continue
        poly = _footprint(*meshes.get(element))
        if poly is None:
            continue
        rect = poly.minimum_rotated_rectangle
        axis = _axis(poly)
        if axis is None:
            continue
        _a, _b, width, length = axis
        risers = getattr(element, "NumberOfRiser", None) or getattr(element, "NumberOfRisers", None)
        treads = int(risers) if risers else max(2, int(round((span[1] - span[0]) / 0.18)))
        centre = rect.centroid
        room = next((r.id for r in rooms
                     if Polygon([(p.x, p.y) for p in r.polygon]).buffer(0.05).contains(centre)), None)
        stairs.append(Stair(
            polygon=[Point(x=x, y=y) for x, y in list(rect.exterior.coords)[:-1]],
            treads=treads, tread_depth_m=round(length / max(treads, 1), 3), width_m=round(width, 3),
            room_id=room, confidence=1.0, verified=True,
        ))

    xs = [p.x for w in walls for p in (w.start, w.end)] + [p.x for r in rooms for p in r.polygon]
    ys = [p.y for w in walls for p in (w.start, w.end)] + [p.y for r in rooms for p in r.polygon]
    doors = sum(1 for o in openings if o.kind == "door")
    return NormalizedFloorplan(
        source_format="ifc", bounds=(min(xs), min(ys), max(xs), max(ys)),
        walls=walls, rooms=rooms, openings=openings, stairs=stairs,
        warnings=[f"IFC storey: {len(walls)} wall pieces cut at {CUT_HEIGHT_M:g} m, "
                  f"{doors} doors, {len(openings) - doors} windows, {len(rooms)} spaces, "
                  f"{len(stairs)} stair flight(s)."],
    )


def _void_of(element):
    """The IfcOpeningElement a door/window fills, if the file links one."""
    for rel in getattr(element, "FillsVoids", None) or []:
        return rel.RelatingOpeningElement
    return None
