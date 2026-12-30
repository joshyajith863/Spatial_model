"""Where products go in a house, and whether they fit.

`design` for one plan: surfaces (a material on the floors, walls or roof, of
one room or of the whole floor) and items (furniture at a plan position).
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from app.design.products import Product
from app.mesh.builder import MeshOptions
from app.models import NormalizedFloorplan

FLAT = {"rug", "picture"}  # nothing collides with these
IN_FRONT_M = 0.3           # a wardrobe this close to a wall covers it
FRAME_M = 0.08              # left free beside a door or window, for its frame
PICTURE_LIFT_M = 1.2
AT_WALL = {"sofa", "bed", "cabinet", "picture", "lamp", "plant"}


class Surface(BaseModel):
    target: Literal["floor", "wall", "roof"]
    room: str | None = None  # None: every room of this floor
    product: str


class Item(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    product: str
    x: float = Field(ge=-1e4, le=1e4)
    y: float = Field(ge=-1e4, le=1e4)
    z_m: float = Field(default=0.0, ge=0, le=20)     # above the floor (pictures)
    rotation_deg: float = 0.0                        # anticlockwise on the plan; 0 faces down the page


class Design(BaseModel):
    surfaces: list[Surface] = Field(default_factory=list, max_length=200)
    items: list[Item] = Field(default_factory=list, max_length=400)


def _poly(points) -> Polygon:
    p = Polygon([(q.x, q.y) for q in points])
    return p if p.is_valid else p.buffer(0)


def _line(o) -> LineString:
    return LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])


def _strip(o, half: float, extra: float = 0.0) -> Polygon:
    return _line(o).buffer(half + extra, cap_style=2) if _line(o).length > 1e-6 else Polygon()


def _walls(fp: NormalizedFloorplan, opts: MeshOptions):
    return [_line(w).buffer((w.thickness_m or opts.wall_thickness_m) / 2, cap_style=3)
            for w in fp.walls if _line(w).length > 1e-6]


def _half(fp, o, opts) -> float:
    if o.wall_index is not None and 0 <= o.wall_index < len(fp.walls):
        return (fp.walls[o.wall_index].thickness_m or opts.wall_thickness_m) / 2
    return opts.wall_thickness_m / 2


def _solid(fp: NormalizedFloorplan, opts: MeshOptions):
    return unary_union([*_walls(fp, opts), *(_strip(o, _half(fp, o, opts), 0.01) for o in fp.openings)])


def _largest(g) -> Polygon:
    return max((p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"),
               key=lambda p: p.area, default=Polygon())


def room_shapes(fp: NormalizedFloorplan, opts: MeshOptions | None = None) -> dict[str, Polygon]:
    """Each room out to its wall faces. Rooms read from an image have bites
    taken out (door swings, fittings); the space between the walls does not.
    Rooms that share one space (open plan) are split where the plan splits them."""
    opts = opts or MeshOptions()
    rooms = {r.id: _poly(r.polygon) for r in fp.rooms if len(r.polygon) >= 3}
    if not rooms:
        return {}
    solid = _solid(fp, opts)
    x0, y0, x1, y1 = unary_union([*rooms.values(), solid]).bounds
    space = box(x0 - 1, y0 - 1, x1 + 1, y1 + 1).difference(solid)
    cells = [c for c in getattr(space, "geoms", [space]) if c.bounds[0] > x0 - 0.9]  # not the outdoors
    out = {}
    for cell in cells:
        inside = {rid: room for rid, room in rooms.items()
                  if cell.intersection(room).area > 0.5 * room.area}
        if len(inside) == 1:
            (rid, room), = inside.items()
            if cell.area < 2.0 * room.area:
                out[rid] = Polygon(cell.exterior)
                continue
        shapes = {}
        for rid, room in inside.items():
            others = unary_union([r for other, r in inside.items() if other != rid])
            taken = unary_union(list(shapes.values()))
            shapes[rid] = room.buffer(0.3, join_style=2).intersection(cell).difference(others).difference(taken)
        # Floor that no room claimed goes to the room it borders most.
        rest = cell.difference(unary_union(list(shapes.values())))
        for piece in getattr(rest, "geoms", [rest]):
            if shapes and piece.geom_type == "Polygon" and piece.area > 0.05:
                edge = piece.buffer(0.02)
                rid = max(shapes, key=lambda r: edge.intersection(shapes[r]).area)
                if edge.intersection(shapes[rid]).area > 0 and piece.area < inside[rid].area:
                    shapes[rid] = unary_union([shapes[rid], piece.buffer(0.001)])
        for rid, shape in shapes.items():
            out[rid] = Polygon(_largest(shape).exterior)
    return {rid: out[rid] if rid in out and not out[rid].is_empty else _largest(room)
            for rid, room in rooms.items()}  # in the plan's order


def wall_faces(fp: NormalizedFloorplan, shape: Polygon, opts: MeshOptions | None = None) -> list[list]:
    """The wall faces round a room as upright rectangles [x0, y0, x1, y1, z0, z1]
    (z1 None: up to the ceiling), with the doors and windows left out."""
    opts = opts or MeshOptions()
    cuts = []
    for o in fp.openings:
        strip = _strip(o, _half(fp, o, opts), 0.15)
        if strip.intersects(shape.exterior):
            sill = 0.0 if o.kind == "door" else (o.sill_m if o.sill_m is not None else opts.window_sill_m)
            head = o.head_m or (opts.door_height_m if o.kind == "door" else opts.window_head_m)
            cuts.append((strip, sill, head))
    faces = []
    ring = list(shape.exterior.coords)
    if shape.exterior.is_ccw:
        ring.reverse()  # clockwise: the room is on the right of every edge
    near_wall = _solid(fp, opts).buffer(0.02)
    for a, b in zip(ring, ring[1:]):
        edge = LineString([a, b])
        if edge.length < 0.03:
            continue
        stops = {0.0, edge.length}
        for strip, _, _ in cuts:
            hit = edge.intersection(strip)
            for g in getattr(hit, "geoms", [hit]):
                if g.geom_type == "LineString" and not g.is_empty:
                    stops |= {edge.project(Point(c)) for c in g.coords}
        marks = sorted(stops)
        for s, t in zip(marks, marks[1:]):
            if t - s < 0.01:
                continue
            mid = edge.interpolate((s + t) / 2)
            p, q = edge.interpolate(s), edge.interpolate(t)
            if not near_wall.contains(mid):
                continue  # an open side, no wall there
            base = [round(v, 3) for v in (p.x, p.y, q.x, q.y)]
            cut = next((c for c in cuts if c[0].buffer(1e-6).contains(mid)), None)
            if cut is None:
                faces.append([*base, 0.0, None])
            else:
                if cut[1] > 0.02:
                    faces.append([*base, 0.0, round(cut[1], 3)])
                faces.append([*base, round(cut[2], 3), None])
    return faces


def _cabinets(fp: NormalizedFloorplan) -> list[Polygon]:
    return [_poly(c.polygon) for c in fp.cabinets if len(c.polygon) >= 3]


def without(fp: NormalizedFloorplan, *ids: str) -> NormalizedFloorplan:
    """The plan without these wardrobes (without any, when none is named): one is not in its own way."""
    return fp.model_copy(update={"cabinets": [c for c in fp.cabinets if ids and c.id not in ids]})


def free_walls(fp: NormalizedFloorplan, shape: Polygon, opts: MeshOptions | None = None) -> list[list]:
    """The wall faces round a room where something can hang or stand, as `wall_faces`
    gives them: in one piece as far as they are straight, without what a built-in wardrobe or the frame of a door or window covers."""
    whole: list[list] = []
    for face in wall_faces(fp, shape, opts):
        for i, last in enumerate(whole):
            if last[4:] == face[4:] and math.dist(last[2:4], face[:2]) < 0.02 \
                    and _line_of([*last[:2], *face[2:4]]).distance(Point(face[:2])) < 0.015:
                whole[i] = [*last[:2], *face[2:]]
                break
        else:
            whole.append(face)
    for i, a in enumerate(whole):                      # the ring starts in the middle of a wall
        for b in whole[:i]:
            if a[4:] == b[4:] and math.dist(a[2:4], b[:2]) < 0.02 and _line_of([*a[:2], *b[2:4]]).distance(Point(b[:2])) < 0.015:
                b[:2], a[4] = a[:2], -1.0
                break
    whole = [f for f in whole if f[4] >= 0]
    opts = opts or MeshOptions()
    covered = [c.buffer(0.02, join_style=2) for c in _cabinets(fp)]
    frames = [_strip(o, _half(fp, o, opts), 0.03).buffer(FRAME_M, join_style=2) for o in fp.openings]
    out = []
    for x0, y0, x1, y1, z0, z1 in whole:
        edge = _line_of([x0, y0, x1, y1])
        ux, uy = (x1 - x0) / edge.length, (y1 - y0) / edge.length
        front = Polygon([(x0, y0), (x1, y1), (x1 + uy * IN_FRONT_M, y1 - ux * IN_FRONT_M), (x0 + uy * IN_FRONT_M, y0 - ux * IN_FRONT_M)])
        taken = []
        for c in covered + (frames if z0 == 0 and z1 is None else []):
            hit = front.intersection(c)
            if hit.area > 1e-4:
                along = [(x - x0) * ux + (y - y0) * uy for x, y in hit.convex_hull.exterior.coords]
                taken.append((min(along), max(along)))
        at = 0.0
        for s, t in [*sorted(taken), (edge.length, edge.length)]:
            if s - at > 0.05:
                p, q = edge.interpolate(at), edge.interpolate(s)
                out.append([*(round(v, 3) for v in (p.x, p.y, q.x, q.y)), z0, z1])
            at = max(at, t)
    return out


def _line_of(face) -> LineString:
    return LineString([face[:2], face[2:4]])


def footprint(item: Item, product: Product) -> Polygon:
    rect = box(-product.width_m / 2, -product.depth_m / 2, product.width_m / 2, product.depth_m / 2)
    return affinity.translate(affinity.rotate(rect, item.rotation_deg, origin=(0, 0)), item.x, item.y)


def check(fp: NormalizedFloorplan, design: Design, products: dict[str, Product]) -> dict[str, list[str]]:
    """item id -> what is wrong with where it stands."""
    opts = MeshOptions()
    # A little slack, so furniture pushed flat against a wall is fine.
    walls = unary_union([_line(w).buffer(max((w.thickness_m or opts.wall_thickness_m) / 2 - 0.03, 0.01),
                                         cap_style=2) for w in fp.walls if _line(w).length > 1e-6])
    doors = [o for o in fp.openings if o.kind == "door"]
    walls = walls.difference(unary_union([_strip(d, 0.3) for d in doors])) if doors else walls
    placed = [(i, products[i.product], footprint(i, products[i.product]))
              for i in design.items if i.product in products]
    # The plan's own wardrobes are items too; as drawn, there is nothing to say about them.
    here, as_drawn = {i.id for i in design.items}, {c.id for c in fp.cabinets if c.id and not c.verified}
    built_in = unary_union([_poly(c.polygon) for c in fp.cabinets if len(c.polygon) >= 3 and c.id not in here])
    notes = {i.id: said for i, p, f in placed if p.shape == "picture" and (said := _hidden(fp, i, p, f, placed, built_in, opts))}
    placed = [(i, p, f) for i, p, f in placed if p.shape not in FLAT]
    for n, (item, product, shape) in enumerate(placed):
        said = []
        if shape.intersection(walls).area > 0.005:
            said.append("goes through a wall")
        if any(shape.intersects(_strip(d, 0.45)) for d in doors):
            said.append("blocks a door")
        if shape.intersection(built_in).area > 0.03 * shape.area:
            said.append("stands in a built-in wardrobe")
        for other, op, os in placed[:n] + placed[n + 1:]:
            tuck = {product.shape, op.shape} == {"chair", "table"}
            overlap = shape.intersection(os).area / max(min(shape.area, os.area), 1e-6)
            if overlap > (0.5 if tuck else 0.03):  # a chair's seat goes under a table
                said.append(f"overlaps the {op.name}")
        if said and item.id not in as_drawn:
            notes[item.id] = said
    return notes


def _hidden(fp, item: Item, product: Product, shape: Polygon, placed, built_in, opts: MeshOptions) -> list[str]:
    """Why nobody sees this picture."""
    if shape.intersection(built_in).area > 0.1 * shape.area:
        return ["is inside a built-in wardrobe"]
    if shape.intersection(unary_union(_walls(fp, opts))).area > 0.3 * shape.area:
        return ["is inside a wall"]
    turn = math.radians(item.rotation_deg)
    view = unary_union([shape, affinity.translate(shape, math.sin(turn) * IN_FRONT_M, -math.cos(turn) * IN_FRONT_M)]).convex_hull
    middle = item.z_m + product.height_m / 2
    return [f"is hidden behind the {p.name}" for i, p, f in placed
            if p.shape not in FLAT and i.z_m < middle < i.z_m + p.height_m and view.intersection(f).area > 0.3 * view.area][:1]


def _on_wall(faces: list[list], product: Product, item: Item) -> Item | None:
    """The piece moved the least to have its back on one of the faces, whole if a face is wide
    enough. (`place.js` does the same while a picture is dragged.)"""
    best = None
    picture = product.shape == "picture"
    for x0, y0, x1, y1, z0, z1 in faces:
        length = math.dist((x0, y0), (x1, y1))
        if (item.z_m < z0 or (z1 is not None and item.z_m + product.height_m > z1)) if picture else (z0 > 0 or length < 0.2):
            continue
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        along = (item.x - x0) * ux + (item.y - y0) * uy
        half = min(product.width_m, length) / 2
        along = min(max(along, half), length - half)
        back = product.depth_m / 2 + 0.01
        x, y = x0 + ux * along + uy * back, y0 + uy * along - ux * back
        rank = (max(product.width_m - length, 0) if picture else 0, math.dist((x, y), (item.x, item.y)))
        if best is None or rank < best[0]:
            best = (rank, x, y, math.degrees(math.atan2(uy, ux)))
    if best is None:
        return None
    return item.model_copy(update={"x": round(best[1], 3), "y": round(best[2], 3), "rotation_deg": round(best[3], 1)})


def hang(fp: NormalizedFloorplan, product: Product, item: Item) -> Item:
    """The picture on the nearest free bit of wall in the house."""
    faces = [f for shape in room_shapes(fp).values() if shape.geom_type == "Polygon" for f in free_walls(fp, shape)]
    return _on_wall(faces, product, item) or item


def against_wall(fp: NormalizedFloorplan, design: Design, products: dict[str, Product],
                 product: Product, room_id: str, item: Item) -> Item:
    """The same piece with its back to the nearest wall of the room it is in."""
    return _on_wall(free_walls(fp, room_shapes(fp)[room_id]), product, item) or item


def suggest_place(fp: NormalizedFloorplan, design: Design, products: dict[str, Product],
                  product: Product, room_id: str) -> Item:
    """A spot in the room where the product fits: against a wall for things that
    stand there, else in the open. Falls back to the middle of the room."""
    shape = room_shapes(fp)[room_id]
    middle = shape.representative_point() if not shape.contains(shape.centroid) else shape.centroid
    lift = PICTURE_LIFT_M if product.shape == "picture" else 0.0
    spots: list[tuple[float, float, float]] = []
    if product.shape in AT_WALL:
        faces = sorted((f for f in free_walls(fp, shape) if f[4] == 0 and f[5] is None),
                       key=lambda f: -math.dist(f[:2], f[2:4]))
        for x0, y0, x1, y1, *_ in faces:
            length = math.dist((x0, y0), (x1, y1))
            if length < product.width_m:
                continue
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            nx, ny = uy, -ux  # into the room
            back = product.depth_m / 2 + 0.01
            turn = math.degrees(math.atan2(nx, -ny))
            for t in (0.5, 0.25, 0.75, 0.0, 1.0):
                along = product.width_m / 2 + t * (length - product.width_m)
                spots.append((x0 + ux * along + nx * back, y0 + uy * along + ny * back, turn))
    if product.shape == "chair":  # round a table in the room, facing it
        for i in design.items:
            table = products.get(i.product)
            if table is None or table.shape != "table" or not shape.contains(Point(i.x, i.y)):
                continue
            if table.width_m < 0.7 or not 0.6 <= table.height_m <= 0.85:   # a side or coffee table
                continue
            w, d = table.width_m / 2, table.depth_m / 2 + product.depth_m * 0.3
            side = table.width_m / 2 + product.depth_m * 0.3
            n = max(1, int(table.width_m / 0.65))
            seats = [((k + 0.5) * 2 * w / n - w, s * d, 0.0 if s > 0 else 180.0) for k in range(n) for s in (1, -1)]
            seats += [(side, 0.0, 270.0), (-side, 0.0, 90.0)]
            for sx, sy, turn in seats:
                at = affinity.rotate(Point(sx, sy), i.rotation_deg, origin=(0, 0))
                spots.append((i.x + at.x, i.y + at.y, (turn + i.rotation_deg) % 360))
    x0, y0, x1, y1 = shape.bounds
    grid = [(x0 + (x1 - x0) * i / 12, y0 + (y1 - y0) * j / 12) for i in range(1, 12) for j in range(1, 12)]
    grid.sort(key=lambda p: math.dist(p, (middle.x, middle.y)))
    spots += [(x, y, turn) for x, y in [(middle.x, middle.y), *grid] for turn in (0.0, 90.0)]
    known = {**products, product.id: product}
    roomy = shape.buffer(0.02)
    for x, y, turn in spots:
        item = Item(id="new", product=product.id, x=round(x, 3), y=round(y, 3), z_m=lift,
                    rotation_deg=round(turn, 1))
        if not roomy.contains(footprint(item, product)):
            continue
        if "new" not in check(fp, Design(items=[*design.items, item]), known) and not (
                product.shape in FLAT and any(
                    known[i.product].shape == product.shape
                    and footprint(i, known[i.product]).intersects(footprint(item, product))
                    for i in design.items if i.product in known)):
            return item
    item = Item(id="new", product=product.id, x=round(middle.x, 3), y=round(middle.y, 3), z_m=lift)
    return hang(fp, product, item) if product.shape == "picture" else item
