"""Buildings: several floors stacked (`/api/buildings`).

A building is a list of levels, each an ordinary blueprint (so every
blueprint endpoint - corrections, voice, egress - works per floor) placed at
a height and moved over the floor below. Three ways in:

    POST /api/buildings/ifc            an IFC (BIM) file: every storey at once
    POST /api/buildings                existing blueprints as levels, bottom up
    POST /api/buildings/split/{id}     one drawing with several floors side by side
    POST /api/buildings/{id}/levels    add one more floor on top

    GET  /api/buildings/{id}           the building
    PATCH/DELETE /api/buildings/{id}/levels/{i}
    GET  /api/buildings/{id}/glb       all floors stacked in one model
"""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.blueprints import BLUEPRINTS, UPLOAD_DIR, glb_disposition
from app.building import align_offset, scale_mismatch, split_floorplan, translate_floorplan
from app.models import Building, Level, NormalizedFloorplan, Point
from app.parsers.ifc_parser import ifc_available, parse_ifc

router = APIRouter()

BUILDINGS: dict[str, dict] = {}   # id -> {"building": Building, "environment": report|None}
DEFAULT_STOREY_M = 3.0


class LevelView(BaseModel):
    index: int
    blueprint_id: str
    name: str
    elevation_m: float
    height_m: float
    offset: Point
    filename: str | None = None
    rooms: int = 0
    floorplan: NormalizedFloorplan | None = None


class BuildingView(BaseModel):
    id: str
    name: str
    source: str
    levels: list[LevelView]
    latitude: float | None = None
    north_offset_deg: float | None = None
    warnings: list[str] = []


class CreateRequest(BaseModel):
    name: str = "Building"
    blueprint_ids: list[str] = Field(..., min_length=1, description="Bottom floor first.")
    height_m: float = Field(DEFAULT_STOREY_M, gt=1.5, le=10.0, description="Floor to floor.")
    align: bool = True


class AddLevelRequest(BaseModel):
    blueprint_id: str
    name: str | None = None
    height_m: float | None = Field(None, gt=1.5, le=10.0)
    align: bool = True


class LevelEdit(BaseModel):
    name: str | None = None
    elevation_m: float | None = Field(None, ge=-20, le=500)
    height_m: float | None = Field(None, gt=1.5, le=10.0)
    offset_x: float | None = None
    offset_y: float | None = None


# --- helpers -------------------------------------------------------------------
def _register(floorplan: NormalizedFloorplan, filename: str, path: str | None = None,
              building_id: str | None = None) -> str:
    blueprint_id = str(uuid.uuid4())
    BLUEPRINTS[blueprint_id] = {
        "filename": filename, "path": path, "status": "draft_ready",
        "floorplan": floorplan, "graph": None, "building_id": building_id,
    }
    return blueprint_id


def _get(building_id: str) -> dict:
    entry = BUILDINGS.get(building_id)
    if not entry:
        raise HTTPException(404, "Building not found")
    return entry


def _floorplan(blueprint_id: str) -> NormalizedFloorplan:
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(404, f"Blueprint {blueprint_id} not found")
    if bp.get("floorplan") is None:
        raise HTTPException(409, f"Blueprint {blueprint_id} has no parsed floorplan")
    return bp["floorplan"]


def _view(entry: dict, full: bool = False) -> BuildingView:
    building: Building = entry["building"]
    levels = []
    for i, level in enumerate(building.levels):
        bp = BLUEPRINTS.get(level.blueprint_id) or {}
        fp = bp.get("floorplan")
        levels.append(LevelView(
            index=i, blueprint_id=level.blueprint_id, name=level.name,
            elevation_m=level.elevation_m, height_m=level.height_m, offset=level.offset,
            filename=bp.get("filename"), rooms=len(fp.rooms) if fp else 0,
            floorplan=fp if full else None))
    return BuildingView(id=building.id, name=building.name, source=building.source, levels=levels,
                        latitude=entry.get("latitude"), north_offset_deg=entry.get("north_offset_deg"),
                        warnings=building.warnings)


def _floor_name(index: int) -> str:
    if index == 0:
        return "Ground floor"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(index % 10 if index % 100 not in (11, 12, 13) else 0, "th")
    return f"{index}{suffix} floor"


def _stack(building: Building, blueprint_id: str, name: str | None, height: float,
           align: bool) -> Level:
    """A new level on top of the building, moved over the floor below."""
    fp = _floorplan(blueprint_id)
    top = max(building.levels, key=lambda lv: lv.elevation_m) if building.levels else None
    elevation = (top.elevation_m + top.height_m) if top else 0.0
    offset = Point(x=0.0, y=0.0)
    if top is not None and align:
        lower = translate_floorplan(_floorplan(top.blueprint_id), top.offset.x, top.offset.y)
        dx, dy, how = align_offset(lower, fp)
        offset = Point(x=dx, y=dy)
        label = name or _floor_name(len(building.levels))
        building.warnings.append(f"{label} placed over {top.name}: {how}.")
        ratio = scale_mismatch(lower, fp)
        if ratio:
            building.warnings.append(
                f"{label} covers {ratio:.1f}x the area of {top.name}: the two drawings may be "
                "at different scales. Calibrate them (POST /api/blueprints/{id}/calibrate).")
    level = Level(blueprint_id=blueprint_id, name=name or _floor_name(len(building.levels)),
                  elevation_m=round(elevation, 3), height_m=height, offset=offset)
    building.levels.append(level)
    BLUEPRINTS[blueprint_id]["building_id"] = building.id
    return level


def _store(building: Building, **extra) -> dict:
    entry = {"building": building, "environment": None, **extra}
    BUILDINGS[building.id] = entry
    return entry


# --- endpoints -------------------------------------------------------------------
@router.get("/status")
def building_status():
    """Which optional engines are installed (IFC import, Radiance)."""
    from app.analysis import radiance

    return {"ifc": ifc_available(), "radiance": radiance.status()}


@router.post("/ifc", response_model=BuildingView)
async def upload_ifc(file: UploadFile = File(...)):
    """An IFC (BIM) model: every storey becomes a level, at its real height."""
    if not ifc_available():
        raise HTTPException(503, "IFC import needs ifcopenshell: pip install ifcopenshell")
    safe = Path(file.filename or "model.ifc").name
    if Path(safe).suffix.lower() != ".ifc":
        raise HTTPException(415, "Expected an .ifc file")
    building_id = str(uuid.uuid4())
    dest = UPLOAD_DIR / f"{building_id}_{safe}"
    dest.write_bytes(await file.read())
    try:
        parsed = parse_ifc(str(dest))
    except Exception as exc:  # noqa: BLE001 - any parse failure is the file's
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not read the IFC file: {exc}") from exc

    building = Building(id=building_id, name=parsed.name, levels=[], source="ifc",
                        warnings=list(parsed.warnings))
    for storey in parsed.storeys:
        blueprint_id = _register(storey.floorplan, f"{safe} · {storey.name}", str(dest), building_id)
        building.levels.append(Level(blueprint_id=blueprint_id, name=storey.name,
                                     elevation_m=storey.elevation_m, height_m=storey.height_m))
    if parsed.latitude is not None:
        building.warnings.append(f"Site latitude from the model: {parsed.latitude:g}.")
    entry = _store(building, latitude=parsed.latitude, north_offset_deg=parsed.north_offset_deg)
    return _view(entry, full=True)


@router.post("", response_model=BuildingView)
def create_building(req: CreateRequest):
    """Stack existing blueprints, bottom floor first."""
    building = Building(id=str(uuid.uuid4()), name=req.name, levels=[], source="levels")
    for blueprint_id in req.blueprint_ids:
        _stack(building, blueprint_id, None, req.height_m, req.align)
    return _view(_store(building), full=True)


@router.post("/split/{blueprint_id}", response_model=BuildingView)
def split_blueprint(blueprint_id: str,
                    height_m: float = Query(DEFAULT_STOREY_M, gt=1.5, le=10.0),
                    align: bool = Query(True)):
    """One sheet showing several floors side by side: one level per drawing,
    in reading order (left to right, else top to bottom) from the ground up."""
    fp = _floorplan(blueprint_id)
    parts = split_floorplan(fp)
    if len(parts) < 2:
        raise HTTPException(422, "Only one floor plan was found on this sheet.")
    source = BLUEPRINTS[blueprint_id]
    building = Building(id=str(uuid.uuid4()), name=Path(source["filename"] or "Building").stem,
                        levels=[], source="split")
    for i, part in enumerate(parts):
        child = _register(part, f"{source['filename']} · {_floor_name(i)}", source.get("path"))
        _stack(building, child, _floor_name(i), height_m, align)
    building.warnings.append(
        f"Split into {len(parts)} floors in reading order; if the order is wrong, "
        "change each level's elevation (PATCH /api/buildings/{id}/levels/{index}).")
    return _view(_store(building), full=True)


@router.get("/{building_id}", response_model=BuildingView)
def get_building(building_id: str, full: bool = Query(False, description="Include each level's floorplan.")):
    return _view(_get(building_id), full=full)


@router.post("/{building_id}/levels", response_model=BuildingView)
def add_level(building_id: str, req: AddLevelRequest):
    entry = _get(building_id)
    if any(lv.blueprint_id == req.blueprint_id for lv in entry["building"].levels):
        raise HTTPException(409, "That blueprint is already a level of this building")
    top = max(entry["building"].levels, key=lambda lv: lv.elevation_m, default=None)
    height = req.height_m or (top.height_m if top else DEFAULT_STOREY_M)
    _stack(entry["building"], req.blueprint_id, req.name, height, req.align)
    entry["environment"] = None
    return _view(entry, full=True)


@router.patch("/{building_id}/levels/{index}", response_model=BuildingView)
def edit_level(building_id: str, index: int, req: LevelEdit):
    entry = _get(building_id)
    levels = entry["building"].levels
    if not 0 <= index < len(levels):
        raise HTTPException(404, "No such level")
    level = levels[index]
    if req.name is not None:
        level.name = req.name
    # Raising a floor, or making it taller, lifts every floor above it with it.
    lift = 0.0
    if req.elevation_m is not None:
        lift += req.elevation_m - level.elevation_m
        level.elevation_m = req.elevation_m
    if req.height_m is not None:
        lift += req.height_m - level.height_m
        level.height_m = req.height_m
    if lift:
        for above in levels[index + 1:]:
            above.elevation_m = round(above.elevation_m + lift, 4)
    if req.offset_x is not None or req.offset_y is not None:
        level.offset = Point(x=req.offset_x if req.offset_x is not None else level.offset.x,
                             y=req.offset_y if req.offset_y is not None else level.offset.y)
    entry["environment"] = None
    return _view(entry, full=True)


@router.delete("/{building_id}/levels/{index}", response_model=BuildingView)
def delete_level(building_id: str, index: int):
    entry = _get(building_id)
    levels = entry["building"].levels
    if not 0 <= index < len(levels):
        raise HTTPException(404, "No such level")
    if len(levels) == 1:
        raise HTTPException(409, "A building keeps at least one level")
    removed = levels.pop(index)
    for above in levels[index:]:  # the floors above come down into its place
        above.elevation_m = round(above.elevation_m - removed.height_m, 4)
    if removed.blueprint_id in BLUEPRINTS:
        BLUEPRINTS[removed.blueprint_id]["building_id"] = None
    entry["environment"] = None
    return _view(entry, full=True)


@router.get("/{building_id}/glb")
def building_glb(building_id: str, roof: bool = Query(True), ceiling: bool = Query(True)):
    """All floors stacked in one GLB. Node names carry the level ("L1_walls",
    "L1_anchor_room_3", "L1_plan_origin"); the top floor's "roof" and
    "ceiling" keep their plain names."""
    from app.mesh.builder import LevelInput, MeshOptions, build_building_glb

    entry = _get(building_id)
    levels = [LevelInput(fp, level.elevation_m, level.height_m, level.name)
              for level, fp in ordered_levels(entry["building"])]
    try:
        glb = build_building_glb(levels, MeshOptions(include_roof=roof, include_ceiling=ceiling))
    except ValueError as exc:
        raise HTTPException(422, f"Could not build the building: {exc}") from exc
    return Response(content=glb, media_type="model/gltf-binary",
                    headers={"Content-Disposition": glb_disposition(entry["building"].name),
                             "Cache-Control": "no-store"})


def ordered_levels(building: Building) -> list[tuple[Level, NormalizedFloorplan]]:
    """Levels in their stored order (the GLB's L0, L1... match the API's indices)."""
    return [(level, translate_floorplan(_floorplan(level.blueprint_id), level.offset.x, level.offset.y))
            for level in building.levels]
