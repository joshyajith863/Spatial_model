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


LabelSource = Literal["human", "drawing", "ocr", "fixtures", "llm", "rules"]


class Room(BaseModel):
    id: str
    label: str | None = None
    polygon: list[Point]
    area_m2: float
    inferred: bool = False  # True if derived from walls, not read from a rooms layer
    # Where the label came from, so automatic passes never overwrite a person:
    # "human" > "drawing" (DXF text) > "ocr" > "fixtures" > "llm" > "rules".
    label_source: LabelSource | None = None
    label_confidence: float | None = None
    label_reason: str | None = None  # why an automatic pass chose the label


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
    verified: bool = False  # a person confirmed or corrected it
    # Heights above the floor when the source says (IFC); None = mesh defaults.
    sill_m: float | None = None
    head_m: float | None = None
    # Share of a window that opens for air (0 = fixed glazing); None = unknown,
    # the analysis then assumes its default.
    openable: float | None = None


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
    verified: bool = False  # a person confirmed it


class Fixture(BaseModel):
    """A sanitary fixture read from the drawing (raster plans): toilet bowl or
    basin ("round") or bathtub. Evidence for room types, for rules and the LLM."""

    kind: Literal["round", "bathtub"]
    center: Point
    size_m: float
    room_id: str | None = None


class Cabinet(BaseModel):
    """A built-in wardrobe (or other tall cabinet) read from the drawing
    (raster plans): a row of cabinet units standing against a wall."""

    polygon: list[Point]          # footprint rectangle
    width_m: float
    depth_m: float
    height_m: float = 2.1
    units: int = 1                # cells drawn in the row
    id: str | None = None         # given when it is first shown as a movable piece (app/design/fitted.py)
    turn_deg: float | None = None  # which way its front faces, as for furniture: 0 is down the page
    room_id: str | None = None
    confidence: float = 0.6
    verified: bool = False


class Assumption(BaseModel):
    """A judgement an automatic reviewer (LLM or rules) made about the plan.

    `op` is the edit it implies (see app/edits.py); `applied` says whether it
    was applied on its own (only to things no person has set) or left as a
    suggestion for a person to accept.
    """

    target: str               # "room_3", "stair 0", "opening 5"
    claim: str                # "Sauna", "not a stair", ...
    reason: str = ""
    confidence: float = 0.5
    source: Literal["llm", "rules"] = "rules"
    op: dict | None = None
    applied: bool = False


class Correction(BaseModel):
    """One correction a person made, in their words, and what it became."""

    text: str
    ops: list[dict] = []
    interpreted_by: Literal["llm", "rules", "structured"] = "rules"
    notes: list[str] = []


class NormalizedFloorplan(BaseModel):
    source_format: str
    units: str = "m"  # all coordinates normalised to metres
    bounds: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    walls: list[Wall]
    rooms: list[Room]
    openings: list[Opening] = []  # doors/windows
    stairs: list[Stair] = []      # raster plans: runs of evenly spaced treads
    fixtures: list[Fixture] = []  # raster plans: toilets, basins, bathtubs
    cabinets: list[Cabinet] = []  # raster plans: built-in wardrobes
    assumptions: list[Assumption] = []  # latest review (LLM or rules)
    corrections: list[Correction] = []  # what people told us, in order
    # Raster only: the px/m the image was measured at. Lets the API rescale the
    # whole plan when the user calibrates it (no re-parse, no model run).
    pixels_per_meter: float | None = None
    # Room ids the user marked as building exits. Egress prefers these over the
    # leaf-room guess in SpatialKnowledgeGraph.check_egress.
    exits: list[str] = []
    warnings: list[str] = []


class Level(BaseModel):
    """One storey of a building: a blueprint placed at a height.

    `offset` moves the level's plan so it sits over the level below (plans of
    different floors are drawn with their own origins); it is applied when the
    building is assembled, the blueprint itself is not changed.
    """

    blueprint_id: str
    name: str
    elevation_m: float = 0.0       # finished floor above the ground floor
    height_m: float = 3.0          # floor to floor
    offset: Point = Point(x=0.0, y=0.0)


class Building(BaseModel):
    id: str
    name: str
    levels: list[Level]
    source: Literal["ifc", "split", "levels"] = "levels"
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
