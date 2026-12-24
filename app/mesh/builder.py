"""
3D mesh construction: NormalizedFloorplan -> extruded mesh -> GLB bytes.

Coordinate handling (the one place the y-flip lives):
    Floorplan is 2D in metres, plan-Y pointing "up the page".
    We map plan (x, y) -> world (x, -y) on the ground plane, and extrude
    height along world +Y. A -90 deg rotation about X does this cleanly
    (proper rotation, so normals/winding stay correct for GLB).

This module is pure geometry — no HTTP, no LLM. It only reads a
NormalizedFloorplan and emits a trimesh.Scene / GLB bytes plus metadata.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from app.models import NormalizedFloorplan

# --- Sensible defaults (metres). Exposed so the API can override per request. ---
DEFAULT_WALL_HEIGHT_M = 2.7
DEFAULT_WALL_THICKNESS_M = 0.15
DEFAULT_SLAB_M = 0.06  # floor slab thickness
DEFAULT_DOOR_HEIGHT_M = 2.05
DEFAULT_WINDOW_SILL_M = 0.90
DEFAULT_WINDOW_HEAD_M = 2.10
OPENING_CUT_MARGIN_M = 0.01  # overshoot so the cut clears the wall faces
OPENING_LENGTH_MARGIN_M = 0.02  # widen along the wall; detected openings can be short

# -90 deg about X: (x, y, z) -> (x, z, -y). Height (extrude axis) -> world +Y.
_TO_WORLD = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0])


@dataclass
class MeshOptions:
    wall_height_m: float = DEFAULT_WALL_HEIGHT_M
    wall_thickness_m: float = DEFAULT_WALL_THICKNESS_M
    slab_m: float = DEFAULT_SLAB_M
    include_floors: bool = True
    include_ceiling: bool = False  # optional; ceilings make interiors feel closed-in
    include_cabinets: bool = True  # built-in wardrobes read from raster plans
    include_glass: bool = True     # a pane of glass in each window
    include_doors: bool = True     # frames, leaves and handles in each door cut
    # Openings: cut door/window voids out of the wall slabs.
    include_openings: bool = True
    door_height_m: float = DEFAULT_DOOR_HEIGHT_M
    window_sill_m: float = DEFAULT_WINDOW_SILL_M
    window_head_m: float = DEFAULT_WINDOW_HEAD_M
    # A simple gable roof over the building's outline (for walking through in VR).
    include_roof: bool = False
    # Empty nodes the viewer uses for voice: "plan_origin" (plan (0, 0)) and
    # "anchor_<room id>" (a point inside each room), on the floor.
    include_anchors: bool = True
    roof_pitch_deg: float = 30.0
    roof_overhang_m: float = 0.4
    # Wide wings get a flat top instead of a tall pyramid.
    roof_max_rise_m: float = 3.0
    # The flat concrete roof ("roof_flat" node, built alongside the pitched one).
    flat_roof_slab_m: float = 0.15
    flat_roof_overhang_m: float = 0.10
    parapet_height_m: float = 0.9
    parapet_thickness_m: float = 0.15


@dataclass
class MeshResult:
    glb: bytes
    triangle_count: int
    bounds: tuple  # (minx, miny, minz, maxx, maxy, maxz) in world metres
    wall_area_m2: float
    floor_area_m2: float
    warnings: list[str] = field(default_factory=list)


def _wall_polygon(wall, thickness: float) -> Polygon:
    """Buffer a wall centreline into a rectangular slab (flat caps, mitre joins)."""
    line = LineString([(wall.start.x, wall.start.y), (wall.end.x, wall.end.y)])
    if line.length == 0:
        # Degenerate zero-length wall; buffer of a point still yields a square.
        return line.buffer(thickness / 2.0)
    return line.buffer(thickness / 2.0, cap_style=2, join_style=2)


def _thickness(wall, opts: MeshOptions) -> float:
    """Measured thickness when the parser has one, else the caller's default."""
    t = getattr(wall, "thickness_m", None)
    return float(t) if t and t > 0 else opts.wall_thickness_m


def wall_depth_at(floorplan: NormalizedFloorplan, opening, default: float) -> float:
    """How thick a cut centred on the opening must be to go right through the
    wall it sits in. The wall is found by its place, not only by `wall_index`:
    that can be missing, and a line may run off-centre in its wall. A cut that
    is too shallow leaves a skin of wall over the glass."""
    import math

    index = opening.wall_index
    own = floorplan.walls[index] if index is not None and 0 <= index < len(floorplan.walls) else None
    depth = float(own.thickness_m or default) if own is not None else 0.0
    ox, oy = opening.end.x - opening.start.x, opening.end.y - opening.start.y
    length = math.hypot(ox, oy)
    if length < 1e-6:
        return depth or default
    mx, my = (opening.start.x + opening.end.x) / 2, (opening.start.y + opening.end.y) / 2
    for wall in floorplan.walls:
        wx, wy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
        run = math.hypot(wx, wy)
        if run < 1e-6 or abs(wx * ox + wy * oy) / (run * length) < 0.985:
            continue
        along = ((mx - wall.start.x) * wx + (my - wall.start.y) * wy) / run
        off = abs((mx - wall.start.x) * wy - (my - wall.start.y) * wx) / run
        thick = float(wall.thickness_m or default)
        if 0 <= along <= run and off < thick / 2:
            depth = max(depth, min(thick + 2 * off, 2 * thick))
    return depth or default


def _opening_thickness(floorplan: NormalizedFloorplan, opening, opts: MeshOptions) -> float:
    return wall_depth_at(floorplan, opening, opts.wall_thickness_m)


# How far an opening's end may be from a wall and still count as resting on it.
OPENING_ANCHOR_REACH_M = 0.15


def _anchored_openings(floorplan: NormalizedFloorplan, opts: MeshOptions) -> list:
    """Openings that sit in a wall: the only ones that get a lintel/sill.

    At least one end must continue a wall (or an opening already placed)
    that runs in the opening's direction, in line with it. A door detected in
    the middle of a room, pushed outside the building, hanging crosswise off
    a wall end, or lying across a corridor between two walls has nothing to
    hang a lintel from: filling the wall across it would leave a beam floating at door
    height. Those stay in the plan (a person can fix or delete them) but are
    left out of the 3D model.
    """
    import math

    from shapely.geometry import Point as ShapelyPoint

    if not floorplan.openings or not floorplan.walls:
        return []
    shapes = [(w, _wall_polygon(w, _thickness(w, opts)), _thickness(w, opts))
              for w in floorplan.walls]
    reach = OPENING_ANCHOR_REACH_M + OPENING_LENGTH_MARGIN_M

    def supported(opening) -> bool:
        ox, oy = opening.end.x - opening.start.x, opening.end.y - opening.start.y
        length = math.hypot(ox, oy)
        if length < 1e-6:
            return False
        ux, uy = ox / length, oy / length
        mx, my = (opening.start.x + opening.end.x) / 2, (opening.start.y + opening.end.y) / 2
        def in_line(wall, thick) -> bool:
            wx, wy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
            wl = math.hypot(wx, wy)
            if wl < 1e-6 or abs((wx * ux + wy * uy) / wl) < 0.94:
                return False  # not parallel
            offset = abs((mx - wall.start.x) * wy - (my - wall.start.y) * wx) / wl
            return offset <= thick / 2 + OPENING_ANCHOR_REACH_M

        # One end continuing a wall (or an opening already placed) in line is
        # enough: a window may run a little past its wall into a gap.
        for point in (opening.start, opening.end):
            end = ShapelyPoint(point.x, point.y)
            if any(poly.distance(end) <= reach and in_line(w, t) for w, poly, t in shapes):
                return True
        return False

    # Openings next to each other (a window beside a window) rest on one
    # another: grow the supported set until it stops changing.
    anchored: list = []
    pending = list(floorplan.openings)
    while True:
        found = [o for o in pending if supported(o)]
        if not found:
            break
        anchored.extend(found)
        pending = [o for o in pending if not any(o is f for f in found)]
        for o in found:
            thick = _opening_thickness(floorplan, o, opts)
            shapes.append((o, _opening_polygon(o, thick, margin=0.0), thick))
    return [o for o in floorplan.openings if any(o is a for a in anchored)]


def _plan_geometry(floorplan: NormalizedFloorplan, opts: MeshOptions):
    """Return (wall_polygon, floor_polygon) as shapely geoms in plan coords.

    Parsers leave a gap in the wall line at every door/window; the wall is
    filled back in across each opening here, so that the band cut in
    `_wall_meshes` leaves a lintel above doors and a sill + head around windows
    (instead of full-height holes).
    """
    wall_parts = [_wall_polygon(w, _thickness(w, opts)) for w in floorplan.walls]
    if opts.include_openings:
        walls_only = unary_union(wall_parts) if wall_parts else None
        for opening in _anchored_openings(floorplan, opts):
            thick = _opening_thickness(floorplan, opening, opts)
            filler = _opening_polygon(opening, thick, margin=0.0)
            if filler is None:
                continue
            wall_parts.append(filler)
            # A detected opening often stops a few centimetres short of the
            # wall beside it: close that slit (up to SLIT_MAX_M), or it shows as
            # a full-height crack next to the door or window.
            if walls_only is not None:
                longer = _opening_polygon(opening, thick, margin=0.0, along=SLIT_MAX_M)
                extra = longer.difference(filler)
                for piece in getattr(extra, "geoms", [extra]):
                    if not piece.is_empty and piece.intersects(walls_only):
                        wall_parts.append(piece)
    wall_geom = unary_union(wall_parts) if wall_parts else None

    floor_geom = None
    if opts.include_floors and floorplan.rooms:
        floor_parts = []
        for room in floorplan.rooms:
            pts = [(p.x, p.y) for p in room.polygon]
            if len(pts) >= 3:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if not poly.is_empty:
                    floor_parts.append(poly)
        floor_geom = unary_union(floor_parts) if floor_parts else None
        if floor_geom is not None and wall_geom is not None:
            # Carry the slab under the walls next to rooms, so a doorway (a gap
            # between two rooms' polygons) has a floor instead of a hole.
            under = wall_geom.intersection(floor_geom.buffer(0.45))
            # Close the slivers left between neighbouring rooms (up to ~0.8 m)
            # without growing the outline.
            floor_geom = (unary_union([floor_geom, under])
                          .buffer(0.4, join_style=2).buffer(-0.4, join_style=2))
            # Anything enclosed by walls and rooms is indoors (a corner the
            # detector missed, a duct): floor it too, so no ground shows
            # through inside the house.
            shell = unary_union([floor_geom, wall_geom])
            polys = list(getattr(shell, "geoms", [shell]))
            filled = unary_union([Polygon(p.exterior) for p in polys
                                  if isinstance(p, Polygon) and not p.is_empty])
            indoor = filled.difference(wall_geom.buffer(-0.01))
            floor_geom = unary_union([floor_geom, indoor]).buffer(0)

    return wall_geom, floor_geom


def _polygon_parts(geom) -> list[Polygon]:
    """Flatten a (Multi)Polygon / GeometryCollection into plain polygons."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    parts = getattr(geom, "geoms", None)
    if parts is None:
        return []
    out: list[Polygon] = []
    for part in parts:
        out.extend(_polygon_parts(part))
    return out


def _extrude_to_world(geom, height: float) -> list[trimesh.Trimesh]:
    """Extrude a (Multi)Polygon to `height` and rotate into world orientation."""
    out = []
    for poly in _polygon_parts(geom):
        if poly.is_empty or poly.area <= 0:
            continue
        m = trimesh.creation.extrude_polygon(poly, height)
        m.apply_transform(_TO_WORLD)
        out.append(m)
    return out


# --- Openings ---------------------------------------------------------------
SLIT_MAX_M = 0.12  # gap between an opening's end and a wall that is closed


def _opening_polygon(opening, thickness: float,
                     margin: float = OPENING_CUT_MARGIN_M,
                     along: float = OPENING_LENGTH_MARGIN_M) -> Polygon | None:
    """2D footprint of a door/window void: the gap segment, wall-thickness wide."""
    start = (opening.start.x, opening.start.y)
    end = (opening.end.x, opening.end.y)
    length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    if length <= 1e-6:
        return None

    # Widen along the wall a little: an opening detected from the mask can be
    # slightly shorter than the actual gap, which would leave stubs in the doorway.
    ux = (end[0] - start[0]) / length
    uy = (end[1] - start[1]) / length
    start = (start[0] - ux * along, start[1] - uy * along)
    end = (end[0] + ux * along, end[1] + uy * along)

    line = LineString([start, end])
    return line.buffer(thickness / 2.0 + margin, cap_style=2)


CORNER_JAMB_M = 0.08   # solid wall kept between an opening and a crossing wall
FREE_END_JAMB_M = 0.15  # pier closing an opening that runs off the end of its wall


def _closed_ends(floorplan: NormalizedFloorplan, opening, footprint, opts: MeshOptions, walls):
    """The cut of one opening, kept inside its wall.

    * Corners: where the opening runs into a wall that crosses it (a corner,
      or a partition meeting the window), the cut stops CORNER_JAMB_M short,
      so the corner stays solid instead of being cut open.
    * Free ends: where nothing continues the opening's wall line (no wall, no
      other opening), the cut stops FREE_END_JAMB_M short; the wall filled in
      across the opening then closes that end with a small pier, instead of a
      sill and a lintel sticking out with nothing at the end.
    """
    import math

    from shapely.geometry import Point as ShapelyPoint

    ox, oy = opening.end.x - opening.start.x, opening.end.y - opening.start.y
    length = math.hypot(ox, oy)
    if length < 1e-6:
        return footprint
    ux, uy = ox / length, oy / length
    crossing = []
    for wall, poly in walls:
        wx, wy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
        wl = math.hypot(wx, wy)
        if wl > 1e-6 and abs((wx * ux + wy * uy) / wl) < 0.7:
            crossing.append(poly)
    if crossing:
        guard = unary_union(crossing).buffer(CORNER_JAMB_M, join_style=2)
        if guard.intersects(footprint):
            footprint = footprint.difference(guard)

    others = [_opening_polygon(o, 0.3, margin=0.0) for o in floorplan.openings if o is not opening]
    shorten = {}
    for name, point, sign in (("start", opening.start, -1), ("end", opening.end, 1)):
        probe = ShapelyPoint(point.x + sign * ux * 0.25, point.y + sign * uy * 0.25)
        continued = any(poly.distance(probe) < 0.05 for _, poly in walls) or any(
            p is not None and p.distance(probe) < 0.05 for p in others)
        if not continued:
            shorten[name] = FREE_END_JAMB_M + OPENING_LENGTH_MARGIN_M
    if shorten:
        a = (opening.start.x + ux * shorten.get("start", -OPENING_LENGTH_MARGIN_M),
             opening.start.y + uy * shorten.get("start", -OPENING_LENGTH_MARGIN_M))
        b = (opening.end.x - ux * shorten.get("end", -OPENING_LENGTH_MARGIN_M),
             opening.end.y - uy * shorten.get("end", -OPENING_LENGTH_MARGIN_M))
        if (b[0] - a[0]) * ux + (b[1] - a[1]) * uy <= 0.2:
            return None  # nothing sensible left to cut
        band = LineString([a, b]).buffer(10.0, cap_style=2)  # keep only this stretch along the wall
        footprint = footprint.intersection(band)
    # Trimmed at a crossing wall, a slanted opening can leave a sliver on that
    # wall's far side. A door is one hole; a window may go on past the wall.
    pieces = sorted(getattr(footprint, "geoms", [footprint]), key=lambda g: g.area, reverse=True)
    pieces = [g for g in pieces if g.area >= max(1e-4, 0.1 * pieces[0].area)]
    if not pieces:
        return None
    return pieces[0] if opening.kind == "door" or len(pieces) == 1 else unary_union(pieces)


def _opening_cuts(floorplan: NormalizedFloorplan, opts: MeshOptions):
    """(z0, z1, footprint) for every opening that can be cut."""
    cuts = []
    top = max(0.0, opts.wall_height_m)
    walls = [(w, _wall_polygon(w, _thickness(w, opts))) for w in floorplan.walls]
    for opening in _anchored_openings(floorplan, opts):
        # Heights from the source (IFC) when it has them, else the defaults.
        if opening.kind == "door":
            z0, z1 = 0.0, min(opening.head_m or opts.door_height_m, top)
        else:
            sill = opening.sill_m if opening.sill_m is not None else opts.window_sill_m
            z0 = min(sill, top)
            z1 = min(opening.head_m or opts.window_head_m, top)
        if z1 - z0 <= 1e-3:
            continue
        footprint = _opening_polygon(opening, _opening_thickness(floorplan, opening, opts))
        if footprint is not None:
            footprint = _closed_ends(floorplan, opening, footprint, opts, walls)
        if footprint is not None:
            cuts.append((z0, z1, footprint))
    return cuts


GLASS_RGBA = [0.62, 0.78, 0.86, 0.28]
GLASS_M = 0.024  # pane thickness


def _glass_mesh(floorplan: NormalizedFloorplan, opts: MeshOptions) -> trimesh.Trimesh | None:
    """A pane of glass in every window cut, in the middle of the wall."""
    top = max(0.0, opts.wall_height_m)
    walls = [(w, _wall_polygon(w, _thickness(w, opts))) for w in floorplan.walls]
    panes = []
    for opening in _anchored_openings(floorplan, opts):
        if opening.kind != "window":
            continue
        sill = opening.sill_m if opening.sill_m is not None else opts.window_sill_m
        z0, z1 = min(sill, top), min(opening.head_m or opts.window_head_m, top)
        if z1 - z0 <= 0.05:
            continue
        footprint = _opening_polygon(opening, _opening_thickness(floorplan, opening, opts))
        if footprint is not None:
            footprint = _closed_ends(floorplan, opening, footprint, opts, walls)
        if footprint is None:
            continue
        # The opening's centre line, run on past both ends, clipped to the cut.
        a = np.array([opening.start.x, opening.start.y])
        b = np.array([opening.end.x, opening.end.y])
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        line = LineString([tuple(a - u), tuple(b + u)]).buffer(GLASS_M / 2, cap_style=2)
        pane = footprint.intersection(line)
        for mesh in _extrude_to_world(pane, z1 - z0):
            mesh.apply_translation([0.0, z0, 0.0])
            panes.append(mesh)
    glass = _combine(panes)
    return _flat(glass) if glass is not None else None


# --- Doors: frame, leaf and handles ----------------------------------------
DOOR_RGBA = [0.80, 0.68, 0.52, 1.0]      # oiled oak leaf
FRAME_RGBA = [0.95, 0.94, 0.91, 1.0]     # painted frame and casing
HANDLE_RGBA = [0.78, 0.78, 0.80, 1.0]    # brushed steel
LINING_M = 0.035      # frame lining inside the opening
CASING_W_M = 0.07     # casing (architrave) on each wall face
CASING_PROUD_M = 0.012
LEAF_M = 0.04
DOUBLE_LEAF_M = 1.3   # wider doorways get two leaves
MAX_LEAF_OPENING_M = 2.4  # wider still: an open passage or a garage, frame only


def _box(x0, x1, y0, y1, z0, z1) -> trimesh.Trimesh:
    return trimesh.creation.box(
        extents=[x1 - x0, y1 - y0, z1 - z0],
        transform=trimesh.transformations.translation_matrix([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]))


def _handle(x: float, height: float, side: float) -> trimesh.Trimesh:
    """Lever handles on both faces of a leaf; `side` = +1 lever toward +x."""
    parts = []
    for face in (1.0, -1.0):
        z = face * (LEAF_M / 2)
        rose = trimesh.creation.cylinder(radius=0.026, height=0.012, sections=24)
        rose.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        rose.apply_translation([x, height, z + face * 0.006])
        neck = trimesh.creation.cylinder(radius=0.009, height=0.045, sections=12)
        neck.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        neck.apply_translation([x, height, z + face * 0.03])
        lever = _box(min(x, x + side * 0.13), max(x, x + side * 0.13), height - 0.011, height + 0.011,
                     z + face * 0.045, z + face * 0.067)
        lever.apply_translation([0, 0, 0])
        parts += [rose, neck, lever]
    plate = trimesh.util.concatenate(parts)
    return plate


def _door_parts(floorplan: NormalizedFloorplan, opts: MeshOptions):
    """(frames, leaves) for every door cut. Frames is one mesh in world
    coordinates. Each leaf is (leaf mesh, handle mesh, matrix): the meshes are
    in the leaf's own frame (x along the door from its hinge, y up, z across
    the wall) and the matrix puts the hinge in the world, so a viewer can
    swing the leaf by turning its node about y."""
    top = max(0.0, opts.wall_height_m)
    walls = [(w, _wall_polygon(w, _thickness(w, opts))) for w in floorplan.walls]
    frames, leaves = [], []
    for opening in _anchored_openings(floorplan, opts):
        if opening.kind != "door":
            continue
        height = min(opening.head_m or opts.door_height_m, top)
        thick = _opening_thickness(floorplan, opening, opts)
        footprint = _opening_polygon(opening, thick)
        if footprint is not None:
            footprint = _closed_ends(floorplan, opening, footprint, opts, walls)
        if footprint is None or height < 1.0:
            continue
        a = np.array([opening.start.x, opening.start.y])
        b = np.array([opening.end.x, opening.end.y])
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        along = [float(np.dot(np.array(c) - a, u)) for c in footprint.exterior.coords]
        s0, s1 = min(along), max(along)
        width = s1 - s0
        if width < 0.5:
            continue
        theta = float(np.arctan2(u[1], u[0]))

        def placed(origin_s):
            p = a + u * origin_s
            m = trimesh.transformations.rotation_matrix(theta, [0, 1, 0])
            m[:3, 3] = [p[0], 0.0, -p[1]]
            return m

        base = placed(s0)
        half = thick / 2
        # Lining inside the opening, casing proud of both wall faces.
        parts = [_box(0, LINING_M, 0, height, -half, half),
                 _box(width - LINING_M, width, 0, height, -half, half),
                 _box(0, width, height - LINING_M, height, -half, half)]
        for face in (1.0, -1.0):
            z0, z1 = sorted([face * half, face * (half + CASING_PROUD_M)])
            parts += [_box(-CASING_W_M + LINING_M, LINING_M, 0, height + CASING_W_M - LINING_M, z0, z1),
                      _box(width - LINING_M, width + CASING_W_M - LINING_M, 0, height + CASING_W_M - LINING_M, z0, z1),
                      _box(-CASING_W_M + LINING_M, width + CASING_W_M - LINING_M,
                           height - LINING_M, height + CASING_W_M - LINING_M, z0, z1)]
        frame = trimesh.util.concatenate(parts)
        frame.apply_transform(base)
        frames.append(frame)

        if width > MAX_LEAF_OPENING_M:
            continue
        clear = width - 2 * LINING_M
        leaf_h = height - LINING_M - 0.004
        count = 2 if width > DOUBLE_LEAF_M else 1
        leaf_w = clear / count - 0.004
        for k in range(count):
            # Leaf 0 hangs on the start jamb and runs +x; a second leaf hangs
            # on the far jamb and runs -x.
            sign = 1.0 if k == 0 else -1.0
            x0, x1 = sorted([sign * 0.003, sign * (0.003 + leaf_w)])
            leaf = _box(x0, x1, 0.012, leaf_h, -LEAF_M / 2, LEAF_M / 2)
            grip = sign * (0.003 + leaf_w - 0.065)
            handle = _handle(grip, 1.0, -sign)
            hinge = s0 + LINING_M if k == 0 else s1 - LINING_M
            leaves.append((leaf, handle, placed(hinge)))
    return (_flat(trimesh.util.concatenate(frames)) if frames else None), leaves


def _flat(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Sharp edges: each face gets its own vertices, so the exported normals
    are the faces' (boxes otherwise come out with no normals, or rounded)."""
    mesh.unmerge_vertices()
    normals = np.zeros((len(mesh.vertices), 3))
    normals[mesh.faces.ravel()] = np.repeat(mesh.face_normals, 3, axis=0)
    mesh.vertex_normals = normals  # set now, so the glTF carries them
    return mesh


def _add_door_leaves(scene, leaves, offset, prefix: str = "") -> None:
    for k, (leaf, handle, matrix) in enumerate(leaves):
        name = f"{prefix}door_{k}"
        m = matrix.copy()
        m[:3, 3] += np.asarray(offset, dtype=float)
        _paint(_flat(leaf), DOOR_RGBA)
        scene.add_geometry(leaf, node_name=name, geom_name=name, transform=m)
        _flat(handle)
        handle.visual.material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=HANDLE_RGBA, metallicFactor=0.9, roughnessFactor=0.3)
        scene.add_geometry(handle, node_name=f"{name}_handle", geom_name=f"{name}_handle",
                           parent_node_name=name)


def _wall_meshes(floorplan: NormalizedFloorplan, wall_geom, opts: MeshOptions):
    """Extrude walls band by band so openings become real voids.

    Horizontal slabs instead of booleans: split the wall height at door/window
    edges, subtract the openings active in each band from the 2D plan, then
    extrude that band. Doors leave nothing at the bottom, windows leave a sill
    and a head — with no CSG dependency and no coplanar-face artefacts.
    """
    if wall_geom is None or wall_geom.is_empty:
        return []

    cuts = _opening_cuts(floorplan, opts) if opts.include_openings else []
    if not cuts:
        return _extrude_to_world(wall_geom, opts.wall_height_m)

    top = max(0.0, opts.wall_height_m)
    levels = {0.0, top}
    for z0, z1, _ in cuts:
        levels.update(z for z in (z0, z1) if 0.0 < z < top)
    levels = sorted(levels)

    meshes: list[trimesh.Trimesh] = []
    for z0, z1 in zip(levels, levels[1:]):
        if z1 - z0 <= 1e-6:
            continue
        mid = (z0 + z1) / 2.0
        active = [poly for a, b, poly in cuts if a <= mid <= b]
        geom = wall_geom.difference(unary_union(active)) if active else wall_geom
        if geom.is_empty:
            continue
        for mesh in _extrude_to_world(geom, z1 - z0):
            mesh.apply_translation([0.0, z0, 0.0])
            meshes.append(mesh)
    return meshes


# --- Roof --------------------------------------------------------------------
def _roof_mesh(wall_geom, floor_geom, opts: MeshOptions) -> trimesh.Trimesh | None:
    """An assumed hipped roof that follows the outline, wing by wing (see
    app/mesh/roof.py); the old single gable when the outline will not square up."""
    from app.mesh.roof import hip_roof

    parts = [g for g in (wall_geom, floor_geom) if g is not None and not g.is_empty]
    if not parts:
        return None
    try:
        built = hip_roof(unary_union(parts), opts.wall_height_m, opts.roof_pitch_deg,
                         opts.roof_overhang_m, opts.roof_max_rise_m)
    except Exception:  # noqa: BLE001 - odd geometry: fall back to the gable
        built = None
    if built is None:
        return _gable_mesh(wall_geom, floor_geom, opts)
    v, f = built
    # Double-sided (seen from inside in VR). The underside gets its own copy of
    # the vertices, or the shared normals cancel out and the roof shades flat.
    verts = np.vstack([v, v])
    faces = np.vstack([f, f[:, ::-1] + len(v)])
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.apply_transform(_TO_WORLD)
    return mesh


CABINET_RGBA = [0.93, 0.91, 0.86, 1.0]     # painted cabinet doors
FLAT_ROOF_RGBA = [0.70, 0.69, 0.66, 1.0]   # concrete
PITCHED_ROOF_RGBA = [0.55, 0.22, 0.16, 1.0]  # clay tiles


def _flat_roof_mesh(wall_geom, floor_geom, opts: MeshOptions) -> trimesh.Trimesh | None:
    """A flat reinforced-concrete roof: a slab over the outline (courtyards stay
    open) with a low parapet wall round its edge, as on most flat-roofed houses."""
    parts = [g for g in (wall_geom, floor_geom) if g is not None and not g.is_empty]
    if not parts:
        return None
    lip = opts.flat_roof_overhang_m
    with np.errstate(all="ignore"):  # mitred buffers warn on zero-length edges
        outline = unary_union(parts).buffer(0.25, join_style=2).buffer(-0.25, join_style=2)
        if outline.is_empty:
            return None
        slab_geom = outline.buffer(lip, join_style=2)
        parapet_geom = slab_geom.difference(
            outline.buffer(lip - opts.parapet_thickness_m, join_style=2))
    meshes = []
    for mesh in _extrude_to_world(slab_geom, opts.flat_roof_slab_m):
        mesh.apply_translation([0.0, opts.wall_height_m, 0.0])
        meshes.append(mesh)
    if opts.parapet_height_m > 0 and not parapet_geom.is_empty:
        for mesh in _extrude_to_world(parapet_geom, opts.parapet_height_m):
            mesh.apply_translation([0.0, opts.wall_height_m + opts.flat_roof_slab_m, 0.0])
            meshes.append(mesh)
    return _combine(meshes)


def _gable_mesh(wall_geom, floor_geom, opts: MeshOptions) -> trimesh.Trimesh | None:
    """A "fake" gable roof: the building outline's minimum rotated rectangle,
    ridge along its long side, eaves at wall height with an overhang, and the
    two gable ends closed. Not a survey of the real roof (plans do not show
    one): it is there so a VR walk-through feels like being inside a house.
    Faces are doubled so the roof is visible from inside and outside.
    """
    parts = [g for g in (wall_geom, floor_geom) if g is not None and not g.is_empty]
    if not parts:
        return None
    outline = unary_union(parts)
    rect = outline.minimum_rotated_rectangle
    if rect.is_empty or rect.area <= 0 or not hasattr(rect, "exterior"):
        return None
    corners = np.array(rect.exterior.coords[:4], dtype=float)
    edges = [corners[(i + 1) % 4] - corners[i] for i in range(4)]
    lengths = [float(np.hypot(*e)) for e in edges]
    k = int(np.argmax(lengths))  # long side: the ridge runs along it
    along = edges[k] / lengths[k]
    across = edges[(k + 1) % 4] / lengths[(k + 1) % 4]
    origin = corners[k]
    long_side, short_side = lengths[k], lengths[(k + 1) % 4]
    o = opts.roof_overhang_m
    rise = (short_side / 2 + o) * np.tan(np.radians(opts.roof_pitch_deg))
    h = opts.wall_height_m

    def at(a, c, z):
        x, y = origin + along * a + across * c
        return [x, y, z]

    # Eaves (with overhang), ridge, and the gable-end triangles over the walls.
    eave_drop = o * np.tan(np.radians(opts.roof_pitch_deg))
    v = [
        at(-o, -o, h - eave_drop), at(long_side + o, -o, h - eave_drop),          # 0,1 eave A
        at(long_side + o, short_side + o, h - eave_drop), at(-o, short_side + o, h - eave_drop),  # 2,3 eave B
        at(-o, short_side / 2, h + rise - eave_drop), at(long_side + o, short_side / 2, h + rise - eave_drop),  # 4,5 ridge
        at(0, 0, h), at(0, short_side, h), at(0, short_side / 2, h + rise - eave_drop),  # 6,7,8 gable 1
        at(long_side, 0, h), at(long_side, short_side, h), at(long_side, short_side / 2, h + rise - eave_drop),  # 9,10,11 gable 2
    ]
    faces = [[0, 1, 5], [0, 5, 4], [2, 3, 4], [2, 4, 5], [6, 8, 7], [9, 10, 11]]
    faces += [f[::-1] for f in faces]  # double-sided
    mesh = trimesh.Trimesh(vertices=np.array(v), faces=np.array(faces), process=False)
    mesh.apply_transform(_TO_WORLD)
    return mesh


def _cabinet_mesh(floorplan: NormalizedFloorplan, wall_height: float) -> trimesh.Trimesh | None:
    """Built-in wardrobes as solid blocks, as tall as read (below the ceiling)."""
    parts = []
    for cabinet in floorplan.cabinets:
        if len(cabinet.polygon) < 3:
            continue
        poly = Polygon([(p.x, p.y) for p in cabinet.polygon]).buffer(0)
        height = min(cabinet.height_m, max(0.3, wall_height - 0.05))
        parts += _extrude_to_world(poly, height)
    return _combine(parts)


def _paint(mesh: trimesh.Trimesh, rgba) -> trimesh.Trimesh:
    r, g, b, a = rgba
    mesh.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[r, g, b, a], metallicFactor=0.0,
        roughnessFactor=0.05 if a < 1.0 else 0.9,
        alphaMode="BLEND" if a < 1.0 else None,
    )
    return mesh


def _combine(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh | None:
    meshes = [m for m in meshes if m is not None and len(m.faces) > 0]
    if not meshes:
        return None
    return trimesh.util.concatenate(meshes)


def _validate(opts: MeshOptions) -> None:
    """Reject options that would silently produce a broken model."""
    if opts.wall_height_m <= 0:
        raise ValueError("wall_height_m must be positive")
    if opts.wall_thickness_m <= 0:
        raise ValueError("wall_thickness_m must be positive")
    if opts.slab_m <= 0:
        raise ValueError("slab_m must be positive")
    if opts.include_openings:
        if not 0 < opts.door_height_m:
            raise ValueError("door_height_m must be positive")
        if not 0 <= opts.window_sill_m < opts.window_head_m:
            raise ValueError("window_sill_m must be >= 0 and below window_head_m")


def build_scene(floorplan: NormalizedFloorplan, opts: MeshOptions | None = None):
    """Build a named trimesh.Scene ('walls', 'floors', optional 'ceiling')."""
    opts = opts or MeshOptions()
    _validate(opts)
    warnings = list(floorplan.warnings)

    wall_geom, floor_geom = _plan_geometry(floorplan, opts)

    walls = _combine(_wall_meshes(floorplan, wall_geom, opts))
    floors = None
    if opts.include_floors:
        floors = _combine(_extrude_to_world(floor_geom, opts.slab_m))

    if walls is None and floors is None:
        raise ValueError("Nothing to extrude: floorplan has no walls and no rooms.")

    if walls is None:
        warnings.append("No wall geometry; extruded rooms only.")
    if floor_geom is None and opts.include_floors:
        warnings.append("No room polygons; no floor slab generated.")

    cut = _anchored_openings(floorplan, opts) if opts.include_openings else []
    loose = len(floorplan.openings) - len(cut) if opts.include_openings else 0
    if loose and walls is not None:
        warnings.append(
            f"{loose} door(s)/window(s) are not on a wall, so the "
            "3D model leaves them out instead of drawing a floating lintel. Delete or "
            "fix them in the plan if they are wrong.")
    if cut and walls is not None:
        doors = sum(1 for o in cut if o.kind == "door")
        warnings.append(
            f"Cut {doors} door(s) and {len(cut) - doors} window(s): doors open to "
            f"{min(opts.door_height_m, opts.wall_height_m):.2f} m, windows span "
            f"{min(opts.window_sill_m, opts.wall_height_m):.2f}-"
            f"{min(opts.window_head_m, opts.wall_height_m):.2f} m."
        )
    elif cut:
        warnings.append("Openings present but there are no walls to cut them into.")

    # Centre the model on the origin and drop the floor to y=0 so the VR
    # camera/teleport plane lines up with the building floor.
    scene = trimesh.Scene()
    shift = _centre_shift([m for m in (walls, floors) if m is not None])
    if walls is not None:
        walls.apply_translation(shift)
        _paint(walls, [0.82, 0.82, 0.85, 1.0])
    if floors is not None:
        floors.apply_translation(shift)
        _paint(floors, [0.62, 0.52, 0.42, 1.0])

    if walls is not None:
        scene.add_geometry(walls, node_name="walls", geom_name="walls")
    if floors is not None:
        scene.add_geometry(floors, node_name="floors", geom_name="floors")

    if opts.include_glass and opts.include_openings and walls is not None:
        glass = _glass_mesh(floorplan, opts)
        if glass is not None:
            glass.apply_translation(shift)
            _paint(glass, GLASS_RGBA)
            scene.add_geometry(glass, node_name="glass", geom_name="glass")

    if opts.include_doors and opts.include_openings and walls is not None:
        frames, leaves = _door_parts(floorplan, opts)
        if frames is not None:
            frames.apply_translation(shift)
            _paint(frames, FRAME_RGBA)
            scene.add_geometry(frames, node_name="door_frames", geom_name="door_frames")
        _add_door_leaves(scene, leaves, shift)

    if opts.include_cabinets and floorplan.cabinets:
        cabinets = _cabinet_mesh(floorplan, opts.wall_height_m)
        if cabinets is not None:
            cabinets.apply_translation(shift)
            _paint(cabinets, CABINET_RGBA)
            scene.add_geometry(cabinets, node_name="cabinets", geom_name="cabinets")
            warnings.append(f"{len(floorplan.cabinets)} built-in wardrobe(s) shown as "
                            "full-height blocks (height assumed).")

    if opts.include_anchors:
        _add_anchors(scene, floorplan, shift)

    if opts.include_roof:
        # Both kinds of roof; the viewer shows one ("pitched" tiles or "flat" concrete).
        for node, build, rgba in (("roof", _roof_mesh, PITCHED_ROOF_RGBA),
                                  ("roof_flat", _flat_roof_mesh, FLAT_ROOF_RGBA)):
            roof = build(wall_geom, floor_geom, opts)
            if roof is not None:
                roof.apply_translation(shift)
                _paint(roof, rgba)
                scene.add_geometry(roof, node_name=node, geom_name=node)
        warnings.append(
            f"Roof (assumed; plans do not show it): a {opts.roof_pitch_deg:g}° hipped roof "
            "following the outline, or a flat concrete roof with a parapet.")

    if opts.include_ceiling:
        ceiling = _combine(_extrude_to_world(floor_geom, opts.slab_m))
        if ceiling is not None:
            # Lift a copy of the floor slab up to wall height as a ceiling plane.
            ceiling.apply_translation([0, opts.wall_height_m, 0])
            ceiling.apply_translation(shift)
            _paint(ceiling, [0.9, 0.9, 0.9, 1.0])
            scene.add_geometry(ceiling, node_name="ceiling", geom_name="ceiling")

    return scene, warnings


def _add_anchors(scene, floorplan: NormalizedFloorplan, shift) -> None:
    """Plan (x, y) sits at world (x, 0, -y) + shift; mark the origin and a
    point inside every room so the viewer can teleport and tell where the
    user stands without knowing the shift."""
    def node(name: str, x: float, y: float) -> None:
        matrix = np.eye(4)
        matrix[:3, 3] = [x + shift[0], 0.0, -y + shift[2]]
        scene.graph.update(frame_to=name, frame_from=scene.graph.base_frame, matrix=matrix)

    node("plan_origin", 0.0, 0.0)
    for room in floorplan.rooms:
        if len(room.polygon) < 3:
            continue
        try:
            from app.voice.assistant import _inside_point

            x, y = _inside_point(room)
        except Exception:  # noqa: BLE001 - a broken polygon just gets no anchor
            continue
        node(f"anchor_{room.id}", x, y)


def _centre_shift(meshes: list[trimesh.Trimesh]) -> list[float]:
    """Translation that centres the footprint at x=z=0 and puts the floor at y=0."""
    if not meshes:
        return [0.0, 0.0, 0.0]
    allb = np.array([m.bounds for m in meshes])  # (n, 2, 3)
    minv = allb[:, 0, :].min(axis=0)
    maxv = allb[:, 1, :].max(axis=0)
    centre_x = (minv[0] + maxv[0]) / 2.0
    centre_z = (minv[2] + maxv[2]) / 2.0
    return [-centre_x, -minv[1], -centre_z]


def build_glb(floorplan: NormalizedFloorplan, opts: MeshOptions | None = None) -> MeshResult:
    """Build the scene and serialise to GLB bytes, returning geometry metadata."""
    scene, warnings = build_scene(floorplan, opts)

    meshes = [g for g in scene.geometry.values()]
    tri_count = int(sum(len(m.faces) for m in meshes))
    wall_area = float(sum(m.area for name, m in scene.geometry.items() if name == "walls"))
    floor_area = float(sum(m.area for name, m in scene.geometry.items() if name == "floors"))

    # World-space bounds of the whole scene.
    try:
        bounds = scene.bounds  # (min, max)
        bounds_t = (float(bounds[0][0]), float(bounds[0][1]), float(bounds[0][2]),
                    float(bounds[1][0]), float(bounds[1][1]), float(bounds[1][2]))
    except Exception:
        bounds_t = (0, 0, 0, 0, 0, 0)

    glb = scene.export(file_type="glb")
    return MeshResult(
        glb=bytes(glb), triangle_count=tri_count, bounds=bounds_t,
        wall_area_m2=round(wall_area, 3), floor_area_m2=round(floor_area, 3),
        warnings=warnings,
    )


# --- Buildings: several storeys stacked -------------------------------------
@dataclass
class LevelInput:
    """One storey for `build_building_scene`: a plan already moved into the
    building's coordinates (level offsets applied), and its height."""

    floorplan: NormalizedFloorplan
    elevation_m: float
    height_m: float
    name: str = ""


def _stair_mesh(stair, floorplan: NormalizedFloorplan, rise_m: float) -> trimesh.Trimesh | None:
    """A straight flight of boxes climbing `rise_m` along the stair's long side.

    Plans do not say which end is the bottom: it is taken to be the end nearer
    a door of the level (people enter a flight at its foot).
    """
    pts = np.array([(p.x, p.y) for p in stair.polygon], dtype=float)
    if len(pts) < 4 or rise_m <= 0:
        return None
    rect = Polygon(pts).minimum_rotated_rectangle
    c = np.array(rect.exterior.coords[:4])
    e1, e2 = c[1] - c[0], c[2] - c[1]
    if np.hypot(*e1) >= np.hypot(*e2):
        a, b, across = (c[0] + c[3]) / 2, (c[1] + c[2]) / 2, float(np.hypot(*e2))
    else:
        a, b, across = (c[0] + c[1]) / 2, (c[3] + c[2]) / 2, float(np.hypot(*e1))
    doors = [((o.start.x + o.end.x) / 2, (o.start.y + o.end.y) / 2)
             for o in floorplan.openings if o.kind == "door"]
    if doors:
        da = min(np.hypot(*(a - d)) for d in doors)
        db = min(np.hypot(*(b - d)) for d in doors)
        if db < da:
            a, b = b, a
    length = float(np.hypot(*(b - a)))
    if length < 0.3:
        return None
    u = (b - a) / length
    n = np.array([-u[1], u[0]])
    steps = max(2, int(stair.treads or round(rise_m / 0.18)))
    run, rise = length / steps, rise_m / steps
    boxes = []
    for i in range(steps):
        p0 = a + u * (i * run)
        p1 = a + u * ((i + 1) * run)
        corners = [p0 - n * across / 2, p1 - n * across / 2, p1 + n * across / 2, p0 + n * across / 2]
        step = trimesh.creation.extrude_polygon(Polygon(corners), rise * (i + 1))
        step.apply_transform(_TO_WORLD)
        boxes.append(step)
    return _combine(boxes)


def build_building_scene(levels: list[LevelInput], opts: MeshOptions | None = None):
    """Stack storeys into one scene.

    Every level gets its walls (full storey height, so they meet the slab
    above), its floor slab with holes over the stairs of the level below, and
    a flight of steps up to the next floor. The roof, and the ceiling when
    asked, go on the top storey only; between storeys the next floor's slab is
    the ceiling. Node names carry the level ("L1_walls", "L1_anchor_room_3",
    "L1_plan_origin") so the viewer can show or hide storeys; the top
    storey's ceiling and roof keep their plain names ("ceiling", "roof").
    """
    from dataclasses import replace

    opts = opts or MeshOptions()
    _validate(opts)
    if not levels:
        raise ValueError("A building needs at least one level.")
    warnings: list[str] = []
    placed = []  # (index, name, mesh, rgba)
    door_leaves = []  # (index, [(leaf, handle, matrix)])
    anchors = []  # (name, x, y, elevation)
    top_index = max(range(len(levels)), key=lambda i: levels[i].elevation_m)

    for i, level in enumerate(levels):
        fp = level.floorplan
        level_opts = replace(opts, wall_height_m=max(level.height_m, 0.5))
        wall_geom, floor_geom = _plan_geometry(fp, level_opts)
        lift = [0.0, level.elevation_m, 0.0]

        walls = _combine(_wall_meshes(fp, wall_geom, level_opts))
        if walls is not None:
            walls.apply_translation(lift)
            placed.append((i, f"L{i}_walls", walls, [0.82, 0.82, 0.85, 1.0]))

        if floor_geom is not None and opts.include_floors:
            below = [lv for lv in levels if lv.elevation_m < level.elevation_m - 0.5]
            if below:
                under = max(below, key=lambda lv: lv.elevation_m)
                voids = [Polygon([(p.x, p.y) for p in st.polygon]).buffer(0.05)
                         for st in under.floorplan.stairs if len(st.polygon) >= 3]
                if voids:
                    floor_geom = floor_geom.difference(unary_union(voids))
            floors = _combine(_extrude_to_world(floor_geom, opts.slab_m))
            if floors is not None:
                floors.apply_translation(lift)
                placed.append((i, f"L{i}_floors", floors, [0.62, 0.52, 0.42, 1.0]))

        above = [lv for lv in levels if lv.elevation_m > level.elevation_m + 0.5]
        rise = (min(lv.elevation_m for lv in above) - level.elevation_m) if above else level.height_m
        flights = [_stair_mesh(st, fp, rise) for st in fp.stairs]
        stairs = _combine([m for m in flights if m is not None])
        if stairs is not None:
            stairs.apply_translation(lift)
            placed.append((i, f"L{i}_stairs", stairs, [0.70, 0.62, 0.52, 1.0]))

        if opts.include_glass and opts.include_openings and walls is not None:
            glass = _glass_mesh(fp, level_opts)
            if glass is not None:
                glass.apply_translation(lift)
                placed.append((i, f"L{i}_glass", glass, GLASS_RGBA))

        if opts.include_doors and opts.include_openings and walls is not None:
            frames, leaves = _door_parts(fp, level_opts)
            if frames is not None:
                frames.apply_translation(lift)
                placed.append((i, f"L{i}_door_frames", frames, FRAME_RGBA))
            door_leaves.append((i, leaves))

        if opts.include_cabinets and fp.cabinets:
            cabinets = _cabinet_mesh(fp, level_opts.wall_height_m)
            if cabinets is not None:
                cabinets.apply_translation(lift)
                placed.append((i, f"L{i}_cabinets", cabinets, CABINET_RGBA))

        if i == top_index:
            if opts.include_roof:
                for node, build, rgba in (("roof", _roof_mesh, PITCHED_ROOF_RGBA),
                                          ("roof_flat", _flat_roof_mesh, FLAT_ROOF_RGBA)):
                    roof = build(wall_geom, floor_geom, level_opts)
                    if roof is not None:
                        roof.apply_translation(lift)
                        placed.append((i, node, roof, rgba))
            if opts.include_ceiling and floor_geom is not None:
                ceiling = _combine(_extrude_to_world(floor_geom, opts.slab_m))
                if ceiling is not None:
                    ceiling.apply_translation([0.0, level.elevation_m + level_opts.wall_height_m, 0.0])
                    placed.append((i, "ceiling", ceiling, [0.9, 0.9, 0.9, 1.0]))

        anchors.append((f"L{i}_plan_origin", 0.0, 0.0, level.elevation_m))
        for room in fp.rooms:
            if len(room.polygon) < 3:
                continue
            try:
                from app.voice.assistant import _inside_point

                x, y = _inside_point(room)
            except Exception:  # noqa: BLE001
                continue
            anchors.append((f"L{i}_anchor_{room.id}", x, y, level.elevation_m))

    if not placed:
        raise ValueError("Nothing to extrude: the levels have no walls and no rooms.")

    # One shift for the whole building, so the storeys stay stacked: centred
    # on x/z, ground floor at y = 0.
    ground = [m for i, name, m, _ in placed if name.startswith("L") and
              levels[i].elevation_m == min(lv.elevation_m for lv in levels)]
    shift = _centre_shift([m for _, _, m, _ in placed])
    shift[1] = -min(float(m.bounds[0][1]) for m in ground) if ground else 0.0
    scene = trimesh.Scene()
    for _i, name, mesh, rgba in placed:
        mesh.apply_translation(shift)
        _paint(mesh, rgba)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    for i, leaves in door_leaves:
        _add_door_leaves(scene, leaves, [shift[0], shift[1] + levels[i].elevation_m, shift[2]], f"L{i}_")
    if opts.include_anchors:
        for name, x, y, elevation in anchors:
            matrix = np.eye(4)
            matrix[:3, 3] = [x + shift[0], elevation + shift[1], -y + shift[2]]
            scene.graph.update(frame_to=name, frame_from=scene.graph.base_frame, matrix=matrix)
    if opts.include_roof:
        warnings.append(f"Roof over the top storey (assumed): a {opts.roof_pitch_deg:g}° hipped roof, "
                        "or a flat concrete roof with a parapet.")
    return scene, warnings


def build_building_glb(levels: list[LevelInput], opts: MeshOptions | None = None) -> bytes:
    scene, _warnings = build_building_scene(levels, opts)
    return bytes(scene.export(file_type="glb"))


# --- A tiny hand-authored sample so the VR viewer is demoable with no upload. ---
def sample_floorplan() -> NormalizedFloorplan:
    """A 3-room rectangle: two interior walls splitting a 8x6 m footprint."""
    from app.models import Point, Room, Wall

    def rect(x0, y0, x1, y1):
        return [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]

    walls = [
        # outer shell
        Wall(start=Point(x=0, y=0), end=Point(x=8, y=0)),
        Wall(start=Point(x=8, y=0), end=Point(x=8, y=6)),
        Wall(start=Point(x=8, y=6), end=Point(x=0, y=6)),
        Wall(start=Point(x=0, y=6), end=Point(x=0, y=0)),
        # interior partitions
        Wall(start=Point(x=3, y=0), end=Point(x=3, y=4)),
        Wall(start=Point(x=3, y=4), end=Point(x=8, y=4)),
        Wall(start=Point(x=5, y=4), end=Point(x=5, y=6)),
    ]
    rooms = [
        Room(id="room_0", label="Living", area_m2=3 * 6, polygon=rect(0, 0, 3, 6)),
        Room(id="room_1", label="Kitchen", area_m2=5 * 4, polygon=rect(3, 0, 8, 4)),
        Room(id="room_2", label="Bedroom", area_m2=4.0, polygon=rect(3, 4, 5, 6)),
        Room(id="room_3", label="Bath", area_m2=3 * 2, polygon=rect(5, 4, 8, 6)),
    ]
    return NormalizedFloorplan(
        source_format="sample", units="m", bounds=(0, 0, 8, 6),
        walls=walls, rooms=rooms, warnings=["Sample floorplan (synthetic)."],
    )
