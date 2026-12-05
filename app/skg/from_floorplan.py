"""NormalizedFloorplan -> SpatialKnowledgeGraph bridge."""

from shapely.geometry import LineString, Polygon

from app.models import NormalizedFloorplan
from app.skg.engine import SpatialKnowledgeGraph


def build_skg(floorplan: NormalizedFloorplan, touch_tolerance: float = 0.3,
              door_tolerance: float = 0.6) -> SpatialKnowledgeGraph:
    """Rooms become nodes; detected doors become edges.

    With the YOLO parser each door is a real segment across a wall gap, so the
    two rooms it touches are connected — no proximity guessing. Rooms that no
    detected door reaches fall back to the old rule (polygons within
    `touch_tolerance`), so a missed door degrades the graph instead of splitting
    the plan into islands.
    """
    skg = SpatialKnowledgeGraph()
    for room in floorplan.rooms:
        if len(room.polygon) >= 3:
            skg.add_room(room.id, Polygon([(p.x, p.y) for p in room.polygon]), label=room.label)

    for room_id in floorplan.exits:
        if room_id in skg.room_geometry:
            skg.mark_exit(room_id)

    linked: set[str] = set()
    for opening in floorplan.openings:
        if opening.kind != "door":
            continue
        line = LineString([(opening.start.x, opening.start.y),
                           (opening.end.x, opening.end.y)])
        touching = [
            room_id for room_id, geometry in skg.room_geometry.items()
            if geometry.distance(line) <= door_tolerance
        ]
        for i, a in enumerate(touching):
            for b in touching[i + 1:]:
                if not skg.graph.has_edge(a, b):
                    skg.add_door(a, b, width_m=opening.width_m)
                linked.update((a, b))

    # Fallback: proximity for rooms no door connected (also the whole graph
    # when the parser produced no doors at all, e.g. DXF).
    for a in [r for r in skg.room_geometry if r not in linked]:
        for b in skg.room_geometry:
            if b == a or skg.graph.has_edge(a, b):
                continue
            if skg.room_geometry[a].distance(skg.room_geometry[b]) <= touch_tolerance:
                skg.add_door(a, b, width_m=0.9)
    return skg
