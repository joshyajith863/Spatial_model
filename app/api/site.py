"""Site-aware screening endpoint (WORKPLAN Phase 10, minimal).

Deterministic only: the analysis lives in `app.analysis.site`; this file validates
input and shapes the response. No LLM is involved.
"""
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.analysis.site import analyse_site
from app.api.blueprints import BLUEPRINTS

router = APIRouter()


class SiteRequest(BaseModel):
    blueprint_id: str
    latitude: float = Field(..., ge=-90, le=90)
    north_offset_deg: float = 0.0  # rotate plan +y to true north (clockwise)
    sill_m: float = Field(0.9, ge=0.0, le=10.0)
    head_m: float = Field(2.1, gt=0.0, le=10.0)


class SiteWindow(BaseModel):
    index: int
    room_id: str | None
    bearing_deg: float
    sector: str
    width_m: float
    area_m2: float


class SiteRoom(BaseModel):
    room_id: str
    label: str | None
    floor_area_m2: float
    glazing_area_m2: float
    window_to_floor: float
    sectors: list[str]


class SiteFinding(BaseModel):
    severity: Literal["info", "warning"]
    category: str
    message: str
    room_id: str | None = None


class SiteReport(BaseModel):
    blueprint_id: str
    latitude: float
    north_offset_deg: float
    sill_m: float
    head_m: float
    summer_noon_altitude_deg: float
    windows: list[SiteWindow]
    rooms: list[SiteRoom]
    findings: list[SiteFinding]
    basis: list[str]


@router.post("/report", response_model=SiteReport)
def site_report(req: SiteRequest):
    """Screen glazing per facade/room for daylight, summer sun and ventilation.

    Needs window openings (YOLO raster upload), because orientation comes from
    each window's matched wall. Latitude only: the summer-noon sun height depends
    on it; longitude would only shift clock time, which this proxy does not model.
    """
    bp = BLUEPRINTS.get(req.blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")
    if not any(opening.kind == "window" for opening in floorplan.openings):
        raise HTTPException(
            status_code=422,
            detail="No windows in this floorplan. Site screening needs window openings "
                   "(upload a raster plan with the YOLO engine).",
        )

    try:
        report = analyse_site(
            floorplan, req.latitude, req.north_offset_deg, req.sill_m, req.head_m
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return SiteReport(blueprint_id=req.blueprint_id, **report)
