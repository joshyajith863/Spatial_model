"""Shared schemas: the intermediate representation every parser converges on,
plus the query vocabulary shared by the API and voice layers.

StructuredQuery lives here (not in app/api/query.py) so that app.voice can
translate text without importing the HTTP layer — that circular import was
flagged in WORKPLAN.md Phase 0.
"""
from typing import Literal

from pydantic import BaseModel


class Point(BaseModel):
    x: float
    y: float


class Wall(BaseModel):
    start: Point
    end: Point
    # Measured thickness (raster plans). None = use the mesh builder's default.
    thickness_m: float | None = None


class Room(BaseModel):
    id: str
    label: str | None = None
    polygon: list[Point]
    area_m2: float
    inferred: bool = False  # True if derived from walls, not read from a rooms layer


class Opening(BaseModel):
    """A door or window: the line across the gap in a wall (metres, y-up).

    `wall_index` points into `NormalizedFloorplan.walls` when the opening could
    be matched to a detected wall; Phase 4 uses this to cut booleans in 3D.
    """

    kind: Literal["door", "window"]
    start: Point
    end: Point
    width_m: float
    wall_index: int | None = None
    confidence: float = 1.0


class Stair(BaseModel):
    """A flight of stairs (raster plans): its footprint and tread layout.

    `polygon` is the footprint rectangle (metres, y-up); treads run across it.
    """

    polygon: list[Point]
    treads: int
    tread_depth_m: float
    width_m: float
    room_id: str | None = None  # room the stair stands in, when one contains it
    confidence: float = 0.7


class NormalizedFloorplan(BaseModel):
    source_format: str
    units: str = "m"  # all coordinates normalised to metres
    bounds: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    walls: list[Wall]
    rooms: list[Room]
    openings: list[Opening] = []  # doors/windows
    stairs: list[Stair] = []      # raster plans: runs of evenly spaced treads
    # Raster only: the px/m the image was measured at. Lets the API rescale the
    # whole plan when the user calibrates it (no re-parse, no model run).
    pixels_per_meter: float | None = None
    # Room ids the user marked as building exits. Egress prefers these over the
    # leaf-room guess in SpatialKnowledgeGraph.check_egress.
    exits: list[str] = []
    warnings: list[str] = []


class StructuredQuery(BaseModel):
    """The fixed vocabulary of graph operations the translator may emit.

    The translator (rules or LLM) only picks an intent and fills slots —
    it never computes areas, distances, or paths.
    """

    intent: Literal["find_path", "compute_area", "check_egress", "unknown"]
    room_from: str | None = None
    room_to: str | None = None
    room: str | None = None
