"""The built-in wardrobes of a plan as pieces that can be moved.

They stay part of the plan (`floorplan.cabinets`), so the 2D plan, the 3D model
and VR all follow; the design shows each as an item with a "fitted-…" product
of its size, and what was done to that item is written back here.
"""

from __future__ import annotations

import math

from shapely.geometry import LineString, Polygon
from shapely.geometry import Point as SPoint
from shapely.ops import unary_union

from app.design import products
from app.design.layout import Item, footprint
from app.models import Cabinet, NormalizedFloorplan, Point


def is_fitted(item: Item) -> bool:
    return item.product.startswith(products.FITTED)


def _frame(cabinet: Cabinet) -> tuple[float, float, float, float, float]:
    """Middle, width along the wall, depth, and the angle of the width."""
    rect = Polygon([(p.x, p.y) for p in cabinet.polygon]).minimum_rotated_rectangle
    a, b, c = rect.exterior.coords[:3]
    long, short = sorted([(a, b), (b, c)], key=lambda e: -math.dist(*e))
    if cabinet.width_m < cabinet.depth_m - 0.02:        # deeper than wide
        long, short = short, long
    return (rect.centroid.x, rect.centroid.y, math.dist(*long), math.dist(*short),
            math.degrees(math.atan2(long[1][1] - long[0][1], long[1][0] - long[0][0])))


def named(fp: NormalizedFloorplan, taken: set[str] = frozenset()) -> list[Cabinet]:
    """The wardrobes, each with an id and a side it faces: away from the nearest wall."""
    cabinets = [c for c in fp.cabinets if len(c.polygon) >= 3 and Polygon([(p.x, p.y) for p in c.polygon]).area > 1e-4]
    ids = {c.id for c in cabinets if c.id} | set(taken)
    for c in cabinets:
        if c.id is None:
            c.id = next(name for n in range(1, 10_000) if (name := f"cab{n}") not in ids)
            ids.add(c.id)
        if c.turn_deg is None:
            x, y, _, depth, angle = _frame(c)
            walls = unary_union([LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in fp.walls])

            def back(turn: float) -> float:
                t = math.radians(turn)
                return SPoint(x - math.sin(t) * depth / 2, y + math.cos(t) * depth / 2).distance(walls) if fp.walls else 0.0
            c.turn_deg = round(min((angle % 360, (angle + 180) % 360), key=back), 1)
    return cabinets


def _item(c: Cabinet) -> Item:
    x, y, width, depth, _ = _frame(c)
    return Item(id=c.id, product=products.fitted_id(width, depth, c.height_m), x=round(x, 3), y=round(y, 3), rotation_deg=c.turn_deg)


def items(fp: NormalizedFloorplan, taken: set[str] = frozenset()) -> list[Item]:
    return [_item(c) for c in named(fp, taken)]


def put_back(fp: NormalizedFloorplan, wanted: list[Item]) -> bool:
    """Make the plan's wardrobes these; one that did not change is left as it was read."""
    old = {c.id: c for c in named(fp)}
    out = []
    for item in wanted:
        was = old.get(item.id)
        if was is not None and _item(was) == item:
            out.append(was)
            continue
        product = products.get(item.product)
        shape = footprint(item, product)
        out.append((was or Cabinet(polygon=[], width_m=1, depth_m=1, confidence=1.0)).model_copy(update={
            "id": item.id, "turn_deg": item.rotation_deg, "verified": True,
            "polygon": [Point(x=round(x, 4), y=round(y, 4)) for x, y in list(shape.exterior.coords)[:4]],
            "width_m": product.width_m, "depth_m": product.depth_m, "height_m": product.height_m,
            "room_id": next((r.id for r in fp.rooms if len(r.polygon) >= 3
                             and Polygon([(p.x, p.y) for p in r.polygon]).buffer(0).contains(shape.centroid)), None)}))
    changed = [c for c in out if old.get(c.id) is not c] or len(out) != len(old)
    if changed:
        fp.cabinets = out
    return bool(changed)
