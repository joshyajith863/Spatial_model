"""NormalizedFloorplan -> SpatialKnowledgeGraph bridge."""

from shapely.geometry import Polygon

from app.edits import opening_rooms
from app.models import NormalizedFloorplan
from app.skg.engine import SpatialKnowledgeGraph


def build_skg(floorplan: NormalizedFloorplan, touch_tolerance: float = 0.3,
              door_tolerance: float = 0.6) -> SpatialKnowledgeGraph:
    """Rooms become nodes; detected doors become edges.

    Each door is a real segment across a wall gap, so it connects the rooms on
    its two sides, not another one that happens to be near. Rooms that no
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
    for opening, touching in zip(floorplan.openings, opening_rooms(floorplan, door_tolerance)):
        if opening.kind != "door":
            continue
        if len(touching) == 2:
            a, b = touching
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
